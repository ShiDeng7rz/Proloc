#!/usr/bin/env python3
"""
Residue-classify training with FiLM + cross-attention-to-text + conv tower head,
using **RAW** ESM-2 (no ProtST overlay) — but otherwise identical to the
ProtST-overlay attn variant.

The ONLY difference from `run_residue_classify_attn.py` is the protein
encoder: we keep raw FAIR ESM-2 weights (loaded by torchdrug `PretrainESM`
from `cfg.protein_model.path`) and *do not* overlay them with the ProtST
ckpt's `protein_model.*` block. The text side (PubMedBERT + text_mlp) is
overlaid with the ProtST checkpoint exactly like the protst_attn variant
— this isolates the comparison to "ProtST-finetuned ESM-2 vs raw ESM-2"
without changing anything else.

Implemented as a custom `_load_protst_text_only` filter that maps only
text-side keys from the ProtST checkpoint (skipping protein_model.*).

Architecture (head, identical to the ProtST-overlay attn variant):
    1) FiLM           h = gamma(text_pooled) * residue + beta(text_pooled)
                         (identity init)
    2) Cross-attention residue queries text tokens (residual + LN, out_proj
                         zero-inited so contributes 0 at step 0)
    3) Conv tower     residual + LN, last layer zero-inited so contributes 0
                         at step 0
    4) Classify       LN -> Linear -> GELU -> Linear -> 1

Wraps `script.run_residue_classify_raw` so the dataset, training loop,
optimizer, distributed metric eval, and resume logic are reused unchanged.
"""

from __future__ import annotations

import logging
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchdrug import core  # noqa: E402

from script.run_residue_classify_attn import (  # noqa: E402
    ResidueClassifyModelAttn,
    TextEncoderWithTokens,
)

import script.run_residue_classify_raw as _shared  # noqa: E402

logger = logging.getLogger(__name__)


# ============================== Build (RAW ESM-2 + ATTN) ====================

def _load_protst_text_only(model, ckpt_path: str):
    """Load ONLY text-side keys from the ProtST checkpoint:
        text_model.model.bert.*           -> text_encoder.bert.*
        text_model.text_mlp.layers.0.*    -> text_encoder.text_mlp.0.*
        text_model.text_mlp.layers.1.*    -> text_encoder.text_mlp.2.*  (ReLU at index 1)
    Skips `protein_model.*` so the raw ESM-2 weights from torchdrug's
    `PretrainESM` init survive untouched.
    """
    ckpt_path = os.path.expanduser(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu")["model"]
    model_dict = model.state_dict()
    load_dict = {}

    n_protein_skipped = 0
    for ckpt_key, ckpt_val in state.items():
        new_key = None

        if ckpt_key.startswith("protein_model."):
            n_protein_skipped += 1
            continue

        if ckpt_key.startswith("text_model.model.bert."):
            new_key = ckpt_key.replace("text_model.model.bert.", "text_encoder.bert.", 1)

        elif ckpt_key.startswith("text_model.text_mlp.layers."):
            rest = ckpt_key.replace("text_model.text_mlp.layers.", "")
            parts = rest.split(".")
            layer_idx = int(parts[0])
            param_name = parts[-1]              # weight or bias
            seq_idx = layer_idx * 2             # 0 -> 0, 1 -> 2
            new_key = f"text_encoder.text_mlp.{seq_idx}.{param_name}"

        if new_key is not None and new_key in model_dict:
            if model_dict[new_key].shape == ckpt_val.shape:
                load_dict[new_key] = ckpt_val

    missing, unexpected = model.load_state_dict(load_dict, strict=False)
    logger.info(
        "Loaded %d text-only keys from ProtST ckpt %s "
        "(skipped %d protein_model.* keys -> raw ESM-2 preserved)",
        len(load_dict), ckpt_path, n_protein_skipped,
    )
    logger.info("  load_state_dict missing=%d unexpected=%d",
                len(missing), len(unexpected))


def build_model_attn_rawesm(cfg, device):
    """RAW ESM-2 + (ProtST-overlay) PubMedBERT + FiLM/xattn/conv head.
    Encoders frozen. Identical to the protst_attn build EXCEPT the protein
    encoder is NOT overlaid with the ProtST `protein_model.*` weights.
    """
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

    # Text-side ProtST overlay only (PubMedBERT + text_mlp).
    # protein_model.* in the ProtST ckpt is intentionally skipped so the raw
    # ESM-2 weights from PretrainESM init remain.
    if cfg.get("protst_checkpoint"):
        _load_protst_text_only(model, cfg.protst_checkpoint)
    else:
        logger.warning(
            "protst_checkpoint is unset; text encoder weights (PubMedBERT + "
            "text_mlp) will stay at their random init!"
        )

    # Hard-freeze both encoders. Trainable head modules: film, text_token_proj,
    # xattn, xattn_ln, conv_tower, conv_ln, classify.
    for p in model.protein_model.parameters():
        p.requires_grad = False
    for p in model.text_encoder.parameters():
        p.requires_grad = False
    logger.info(
        "Frozen: protein_model, text_encoder (all params) "
        "[RAW ESM-2 + ProtST-overlay text + ATTN head]"
    )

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
        "Trainable: %.3fM / %.2fM (%.2f%%)  [head=film+xattn+conv]  RAW-ESM2",
        trainable / 1e6, total / 1e6, 100 * trainable / total,
    )
    for k, v in by_group.items():
        logger.info("    %-20s %.3fM", k, v / 1e6)
    return model.to(device)


# Hand the patched builder over to the shared training pipeline.
_shared.build_model_raw = build_model_attn_rawesm


if __name__ == "__main__":
    _shared.main()
