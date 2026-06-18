#!/usr/bin/env python3
"""
Residue-classify training with FiLM + Conv tower + Late MaxSim head.

Architecture
------------
Frozen encoders (loaded from ProtST overlay):
    - ESM-2-650M             -> per-residue [N_total, D=512]
    - PubMedBERT             -> per-token  [B, T+2, H_text=768]
                              + pooled     [B, D=512]

Trainable head (~1M params):
    1) FiLM         h = gamma(text_pooled) * residue + beta(text_pooled)
                       (identity-init: gamma.bias=1, beta.bias=0)
    2) Conv tower   h = LN(h + Conv1d-tower(h))
                       (last layer zero-init -> contributes 0 at step 0)
    3) Late MaxSim  r_d  = L2_norm(W_r @ h)              [B, L, d]
                    t_d  = L2_norm(W_t @ text_tokens)    [B, T+2, d]
                    sim  = r_d . t_d^T                   [B, L, T+2]
                    sim  = mask(sim, CLS/SEP/PAD on text side)
                    logit = scale * max_j sim + bias

Compared with `run_residue_classify_attn.py` (FiLM + xattn + conv + MLP
classify), this script:
    - drops cross-attention to text tokens (xattn),
    - drops the MLP `classify` head,
    - replaces both with a ColBERT-style late-interaction MaxSim scorer.

The point: text and protein representations only meet at the very last step
(MaxSim score). FiLM is kept because pooled-text modulation of residue
features is cheap and validated. Conv tower is kept for boundary smoothing.

Training pipeline (dataset, distributed metric eval, optimizer, resume) is
reused from `run_residue_classify_raw` by reassigning `_shared.build_model_raw`.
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

from script.run_residue_classify import FiLMInteraction  # noqa: E402
from script.run_residue_classify_attn import TextEncoderWithTokens  # noqa: E402
from script.run_region_contrast import load_protst_checkpoint  # noqa: E402

import script.run_residue_classify_raw as _shared  # noqa: E402

logger = logging.getLogger(__name__)


# ============================== Model =======================================

class ResidueClassifyModelLate(nn.Module):
    """FiLM + Conv tower + Late MaxSim head.

    Forward returns (logit [N_total], num_residues [B]) — same contract as
    `ResidueClassifyModelAttn`, so the shared training/eval pipeline works
    without changes.
    """

    def __init__(self, protein_model, text_encoder: TextEncoderWithTokens,
                 proj_dim: int = 512, maxsim_dim: int = 128,
                 conv_layers: int = 2, conv_kernel: int = 7,
                 use_film: bool = True, use_conv: bool = True,
                 normalize: bool = True, init_scale: float = 10.0):
        super().__init__()
        self.protein_model = protein_model
        self.text_encoder = text_encoder
        self.use_film = use_film
        self.use_conv = use_conv
        self.normalize = normalize

        if use_film:
            self.film = FiLMInteraction(proj_dim)        # gamma/beta, identity init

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

        # MaxSim projections (independent of pooled-text path used by FiLM).
        text_hidden = text_encoder.bert.config.hidden_size      # 768
        self.maxsim_residue_proj = nn.Linear(proj_dim, maxsim_dim)
        self.maxsim_text_proj = nn.Linear(text_hidden, maxsim_dim)

        # CLIP-style temperature + bias map similarity to logit space.
        # init_scale=10 with cosine sim in [-1,1] gives logit in [-10,10],
        # i.e. sigmoid spans roughly the full [0,1] cleanly at init.
        self.maxsim_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.maxsim_bias = nn.Parameter(torch.tensor(0.0))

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
    def _unpad_logits(logit_padded: torch.Tensor, num_residues: torch.Tensor):
        """[B, L_max] -> [N_total]."""
        return td_functional.padded_to_variadic(logit_padded, num_residues)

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

        # 2) FiLM (residue-level pointwise modulation by pooled text)
        if self.use_film:
            text_per_residue = text_pooled.repeat_interleave(num_residues, dim=0)
            h_flat = self.film(residue_feature, text_per_residue)   # [N_total, D]
        else:
            h_flat = residue_feature

        h_padded, residue_mask = self._pad_residues(h_flat, num_residues)
        h_padded = h_padded * residue_mask.unsqueeze(-1).to(h_padded.dtype)

        # 3) Conv tower (residual + LN; last layer zero-inited at step 0)
        if self.use_conv:
            conv_out = self.conv_tower(h_padded.transpose(1, 2)).transpose(1, 2)
            conv_out = conv_out * residue_mask.unsqueeze(-1).to(conv_out.dtype)
            h_padded = self.conv_ln(h_padded + conv_out)

        # 4) Late MaxSim: per-residue logit = scale * max_j cos(r_i, t_j) + bias
        r_proj = self.maxsim_residue_proj(h_padded)                  # [B, L_max, d]
        t_proj = self.maxsim_text_proj(text_token_hidden)             # [B, T+2, d]
        if self.normalize:
            r_proj = F.normalize(r_proj, dim=-1)
            t_proj = F.normalize(t_proj, dim=-1)
        sim = torch.einsum("bld,btd->blt", r_proj, t_proj)            # [B, L_max, T+2]
        # Mask out CLS/SEP/PAD on the text side so MaxSim only matches content tokens
        text_key_pad = ~text_content_mask                              # True = ignore
        sim = sim.masked_fill(text_key_pad.unsqueeze(1), -1e4)
        maxsim = sim.max(dim=-1).values                                # [B, L_max]
        logit_padded = self.maxsim_scale * maxsim + self.maxsim_bias    # [B, L_max]

        # 5) Unpad -> flat [N_total]
        logit_flat = self._unpad_logits(logit_padded, num_residues)
        return logit_flat, num_residues


# ============================== Build (LATE) ================================

def build_model_late(cfg, device):
    """ProtST-overlay encoders + FiLM + Conv tower + Late MaxSim head.
    Encoders frozen; only the head is trainable.
    """
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)
    text_encoder = TextEncoderWithTokens(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )

    head_cfg = cfg.get("head", {})
    model = ResidueClassifyModelLate(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        maxsim_dim=int(head_cfg.get("maxsim_dim", 128)),
        conv_layers=int(head_cfg.get("conv_layers", 2)),
        conv_kernel=int(head_cfg.get("conv_kernel", 7)),
        use_film=bool(head_cfg.get("use_film", True)),
        use_conv=bool(head_cfg.get("use_conv", True)),
        normalize=bool(head_cfg.get("normalize", True)),
        init_scale=float(head_cfg.get("init_scale", 10.0)),
    )

    # Load ProtST overlay (protein_model.* + text_encoder.bert.* + text_encoder.text_mlp.*).
    # MaxSim projections / FiLM / Conv tower / scale-bias are not in the ProtST ckpt
    # and stay at their custom inits.
    if cfg.get("protst_checkpoint"):
        load_protst_checkpoint(model, os.path.expanduser(cfg.protst_checkpoint))

    for p in model.protein_model.parameters():
        p.requires_grad = False
    for p in model.text_encoder.parameters():
        p.requires_grad = False
    logger.info("Frozen: protein_model, text_encoder (all params) [LATE head]")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    by_group = {
        "film": sum(p.numel() for n, p in model.named_parameters()
                    if p.requires_grad and n.startswith("film.")),
        "conv_tower (+ ln)": sum(p.numel() for n, p in model.named_parameters()
                                 if p.requires_grad and (n.startswith("conv_tower.") or n.startswith("conv_ln."))),
        "maxsim_residue_proj": sum(p.numel() for n, p in model.named_parameters()
                                   if p.requires_grad and n.startswith("maxsim_residue_proj.")),
        "maxsim_text_proj":    sum(p.numel() for n, p in model.named_parameters()
                                   if p.requires_grad and n.startswith("maxsim_text_proj.")),
        "maxsim_scale/bias":   sum(p.numel() for n, p in model.named_parameters()
                                   if p.requires_grad and n in ("maxsim_scale", "maxsim_bias")),
    }
    logger.info(
        "Trainable: %.3fM / %.2fM (%.2f%%)  [head=film+conv+maxsim]",
        trainable / 1e6, total / 1e6, 100 * trainable / total,
    )
    for k, v in by_group.items():
        logger.info("    %-25s %.3fM", k, v / 1e6)
    return model.to(device)


# Hand the late builder over to the shared training pipeline.
_shared.build_model_raw = build_model_late


if __name__ == "__main__":
    _shared.main()
