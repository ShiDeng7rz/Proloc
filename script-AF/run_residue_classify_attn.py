#!/usr/bin/env python3
"""
Residue-classify training with FiLM + cross-attention-to-text + conv tower head.

Extends `ResidueClassifyModel` with two additive modules on top of FiLM,
both initialized so that at step 0 the model is *exactly equivalent* to
the FiLM-only baseline:

  Cross-attention to text tokens
    - The text encoder's full token sequence (BERT hidden states, 768-dim)
      is projected to `proj_dim` and used as keys/values.
    - Each residue (after FiLM) is a query.
    - Output projection is zero-initialized → contributes nothing at step 0.
    - Residual + LayerNorm wrap around it.
    Why: lets different residues align to different text tokens, instead of
    sharing a single mean-pooled text vector (FiLM's only signal).

  1-D conv tower
    - 2 (configurable) Conv1d layers, kernel 7 (configurable), padded.
    - Last layer's weights+bias are zero-initialized → contributes nothing at
      step 0 (residual + LayerNorm wrap).
    Why: cheap local context to refine patch boundary smoothness; the test-time
    `decode_topk_intervals` already does a 9-pt moving-average post-hoc, this
    moves that smoothing into the model so training can tune it.

Wraps everything via `script.run_residue_classify_raw` so that distributed
metric eval, dataset, training loop, optimizer, and resume logic are reused.
"""

from __future__ import annotations

import logging
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchdrug import core  # noqa: E402
from torchdrug.layers import functional as td_functional  # noqa: E402

from script.run_residue_classify import (  # noqa: E402
    FiLMInteraction,
)
from script.run_region_contrast import (  # noqa: E402
    TextEncoder,
    load_protst_checkpoint,
)

import script.run_residue_classify_raw as _shared  # noqa: E402

logger = logging.getLogger(__name__)


# ============================== Text encoder w/ tokens ======================

class TextEncoderWithTokens(TextEncoder):
    """Same arch as TextEncoder; additionally returns BERT token features.

    Backbone weights (`bert.*`, `text_mlp.*`) are loaded from the ProtST ckpt
    just like the parent class.
    """

    def forward(self, text_ids, return_tokens: bool = False):
        device = text_ids.device
        B, T = text_ids.shape

        text_ids = text_ids.clone()
        text_ids[text_ids == 0] = self.pad_idx

        cls_col = torch.full((B, 1), self.cls_idx, dtype=torch.long, device=device)
        sep_col = torch.full((B, 1), self.sep_idx, dtype=torch.long, device=device)
        input_ids = torch.cat([cls_col, text_ids, sep_col], dim=1)
        attention_mask = (input_ids != self.pad_idx).long()

        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state          # [B, T+2, 768]

        special = (
            (input_ids == self.cls_idx)
            | (input_ids == self.sep_idx)
            | (input_ids == self.pad_idx)
        )
        content_mask = ~special                     # [B, T+2]
        mask = content_mask.float().unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        pooled_out = self.text_mlp(pooled)          # [B, output_dim]

        if return_tokens:
            return pooled_out, hidden, content_mask
        return pooled_out


# ============================== Model =======================================

class ResidueClassifyModelAttn(nn.Module):
    """FiLM + (optional) cross-attention to text tokens + (optional) conv tower."""

    def __init__(self, protein_model, text_encoder: TextEncoderWithTokens,
                 proj_dim: int = 512, num_attn_heads: int = 4,
                 conv_layers: int = 2, conv_kernel: int = 7,
                 use_film: bool = True, use_xattn: bool = True,
                 use_conv: bool = True):
        super().__init__()
        self.protein_model = protein_model
        self.text_encoder = text_encoder
        self.use_film = use_film
        self.use_xattn = use_xattn
        self.use_conv = use_conv

        if use_film:
            self.film = FiLMInteraction(proj_dim)        # γ/β, identity init

        if use_xattn:
            text_hidden = text_encoder.bert.config.hidden_size      # 768
            self.text_token_proj = nn.Linear(text_hidden, proj_dim)
            self.xattn = nn.MultiheadAttention(
                proj_dim, num_attn_heads, batch_first=True,
            )
            # Zero-init out_proj → at step 0 the residual addition is exactly 0.
            nn.init.zeros_(self.xattn.out_proj.weight)
            nn.init.zeros_(self.xattn.out_proj.bias)
            self.xattn_ln = nn.LayerNorm(proj_dim)

        if use_conv:
            assert conv_layers >= 1
            assert conv_kernel % 2 == 1, "conv_kernel must be odd for symmetric padding"
            convs = []
            pad = conv_kernel // 2
            for i in range(conv_layers):
                conv = nn.Conv1d(proj_dim, proj_dim, conv_kernel, padding=pad)
                if i == conv_layers - 1:
                    nn.init.zeros_(conv.weight)
                    nn.init.zeros_(conv.bias)
                convs.append(conv)
                if i < conv_layers - 1:
                    convs.append(nn.GELU())
            self.conv_tower = nn.Sequential(*convs)
            self.conv_ln = nn.LayerNorm(proj_dim)

        self.classify = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, 1),
        )

    # --- Helpers ---------------------------------------------------------

    @staticmethod
    def _pad_residues(h_flat: torch.Tensor, num_residues: torch.Tensor):
        """Variadic [N_total, D] -> dense [B, L_max, D] + valid mask [B, L_max]."""
        h_padded = td_functional.variadic_to_padded(
            h_flat, num_residues, value=0.0,
        )[0]
        L_max = h_padded.shape[1]
        idx = torch.arange(L_max, device=h_flat.device)
        mask = idx.unsqueeze(0) < num_residues.unsqueeze(1)
        return h_padded, mask

    @staticmethod
    def _unpad_residues(h_padded: torch.Tensor, num_residues: torch.Tensor):
        """[B, L_max, D] -> [N_total, D]."""
        return td_functional.padded_to_variadic(h_padded, num_residues)

    # --- Forward ---------------------------------------------------------

    def forward(self, graph, text_ids):
        prot_out = self.protein_model(graph, graph.residue_feature.float())
        residue_feature = prot_out["residue_feature"]               # [N_total, D]
        num_residues = graph.num_residues.to(residue_feature.device)

        if residue_feature.shape[0] != int(num_residues.sum().item()):
            raise RuntimeError(
                f"residue_feature rows ({residue_feature.shape[0]}) != "
                f"sum(num_residues) ({int(num_residues.sum().item())}). "
                f"Check max_seq_len <= 1022 in config."
            )

        # 1) Text encode (pooled + token-level)
        text_pooled, text_token_hidden, text_content_mask = self.text_encoder(
            text_ids, return_tokens=True,
        )

        # 2) FiLM (residue-level pointwise modulation)
        if self.use_film:
            text_per_residue = text_pooled.repeat_interleave(num_residues, dim=0)
            h_flat = self.film(residue_feature, text_per_residue)   # [N_total, D]
        else:
            h_flat = residue_feature

        h_padded, residue_mask = self._pad_residues(h_flat, num_residues)
        # Zero out padding to be safe (variadic_to_padded already pads with 0 above).
        h_padded = h_padded * residue_mask.unsqueeze(-1).to(h_padded.dtype)

        # 3) Cross-attention to text tokens
        if self.use_xattn:
            text_kv = self.text_token_proj(text_token_hidden)        # [B, T+2, D]
            # key_padding_mask: True = ignore. We want to ignore CLS/SEP/PAD.
            key_padding_mask = ~text_content_mask                    # [B, T+2]
            xattn_out, _ = self.xattn(
                query=h_padded, key=text_kv, value=text_kv,
                key_padding_mask=key_padding_mask, need_weights=False,
            )
            # Mask out padded query rows (no info to update there)
            xattn_out = xattn_out * residue_mask.unsqueeze(-1).to(xattn_out.dtype)
            h_padded = self.xattn_ln(h_padded + xattn_out)

        # 4) Conv tower (residue-local context)
        if self.use_conv:
            # Conv1d expects [B, C, L]
            conv_out = self.conv_tower(h_padded.transpose(1, 2)).transpose(1, 2)
            conv_out = conv_out * residue_mask.unsqueeze(-1).to(conv_out.dtype)
            h_padded = self.conv_ln(h_padded + conv_out)

        # 5) Unpad → [N_total, D] → per-residue logit
        h_flat = self._unpad_residues(h_padded, num_residues)
        logit = self.classify(h_flat).squeeze(-1)                    # [N_total]
        return logit, num_residues


# ============================== Build (ATTN) ================================

def build_model_attn(cfg, device):
    """ProtST-overlay encoders + FiLM + xattn + conv tower. Encoders frozen."""
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)
    text_encoder = TextEncoderWithTokens(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )

    head_cfg = cfg.get("head", {})
    model = ResidueClassifyModelAttn(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        num_attn_heads=int(head_cfg.get("num_attn_heads", 4)),
        conv_layers=int(head_cfg.get("conv_layers", 2)),
        conv_kernel=int(head_cfg.get("conv_kernel", 7)),
        use_film=bool(head_cfg.get("use_film", True)),
        use_xattn=bool(head_cfg.get("use_xattn", True)),
        use_conv=bool(head_cfg.get("use_conv", True)),
    )

    # Load ProtST overlay: protein_model.* + text_encoder.bert.* + text_encoder.text_mlp.*
    # (logit_scale and region_attn from the original ProtST checkpoint don't
    #  exist on this model; load_protst_checkpoint silently skips unmatched keys.)
    if cfg.get("protst_checkpoint"):
        load_protst_checkpoint(model, os.path.expanduser(cfg.protst_checkpoint))

    # Hard-freeze both encoders. The new head modules (film, text_token_proj,
    # xattn, xattn_ln, conv_tower, conv_ln, classify) all stay trainable.
    for p in model.protein_model.parameters():
        p.requires_grad = False
    for p in model.text_encoder.parameters():
        p.requires_grad = False
    logger.info("Frozen: protein_model, text_encoder (all params) [ATTN head]")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    by_group = {
        "film": sum(p.numel() for n, p in model.named_parameters()
                    if p.requires_grad and n.startswith("film.")),
        "text_token_proj": sum(p.numel() for n, p in model.named_parameters()
                               if p.requires_grad and n.startswith("text_token_proj.")),
        "xattn (+ ln)": sum(p.numel() for n, p in model.named_parameters()
                            if p.requires_grad and (n.startswith("xattn.") or n.startswith("xattn_ln."))),
        "conv_tower (+ ln)": sum(p.numel() for n, p in model.named_parameters()
                                 if p.requires_grad and (n.startswith("conv_tower.") or n.startswith("conv_ln."))),
        "classify": sum(p.numel() for n, p in model.named_parameters()
                        if p.requires_grad and n.startswith("classify.")),
    }
    logger.info(
        "Trainable: %.3fM / %.2fM (%.2f%%)  [head=film+xattn+conv]",
        trainable / 1e6, total / 1e6, 100 * trainable / total,
    )
    for k, v in by_group.items():
        logger.info("    %-20s %.3fM", k, v / 1e6)
    return model.to(device)


# Hand the patched builder over to the shared training pipeline.
_shared.build_model_raw = build_model_attn


if __name__ == "__main__":
    _shared.main()
