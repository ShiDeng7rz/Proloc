#!/usr/bin/env python3
"""TexPat-AF: anchor-free span grounding on top of ProtST FiLM+Attention.

This entry point trains the *attention* baseline of ProtST
(`run_residue_classify_attn.py`'s `ResidueClassifyModelAttn`) with two
supplementary modules added on top:

  1. ``AdaLNZeroFusion`` after FiLM + Cross-Attention (and before the Conv
     tower). The alpha scale is zero-initialised so the layer is exactly the
     identity at construction; this protects the backbone from disruption
     before training has a chance to learn a useful ``alpha``.

  2. ``AnchorFreeAuxHead`` — three parallel residue heads (start / end /
     length). ``in_span_logit`` is **not** duplicated; it is supplied by the
     existing ProtST classifier head so the strong residue-level supervision
     is preserved.

The composite loss adds focal BCE on start / end (soft Gaussian targets) and
an L1 length term at the GT start position. Default boundary loss weights
are small (0.5 / 0.5 / 0.1) so the in-span path dominates early training.

Default ``use_adaln_zero`` / ``use_anchor_free`` are both ``False`` so this
file can be invoked with the *unchanged* attention config and behave bit-for-
bit like ``run_residue_classify_attn.py``.

When either flag is enabled:
  * ``train.init_checkpoint`` is **required** (a pretrained attention
    baseline). The script raises ``ValueError`` if it is missing.
  * Stage 1 (default) freezes the backbone and trains only ``adaln_fusion.*``
    and ``anchor_free_aux_head.*``. The optimiser uses two parameter groups:
    anchor-free heads at the base ``optimizer.lr`` (5e-4), AdaLN at
    ``optimizer.lr / 5`` (1e-4) to keep the residual modulation from
    overshooting.
"""

from __future__ import annotations

import argparse
import importlib.util
import gzip
import json
import logging
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

# --------------------------------------------------------------------------
# Path / import setup
# --------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))    # .../script-AF
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _THIS_DIR)

# Anchor-free utility module lives next to this file. The directory name
# (script-AF) contains a dash so we can't import via package syntax; loading
# via importlib lets the module pick up its own dataclasses correctly when
# registered in sys.modules.
_AFC_SPEC = importlib.util.spec_from_file_location(
    "anchor_free_components",
    os.path.join(_THIS_DIR, "anchor_free_components.py"),
)
afc = importlib.util.module_from_spec(_AFC_SPEC)
sys.modules[_AFC_SPEC.name] = afc
_AFC_SPEC.loader.exec_module(afc)

# Attention baseline lives next to this file. Importing it has a side effect
# of setting ``_shared.build_model_raw = build_model_attn`` (their baseline
# builder); we override it again below with ``build_model_attn_af``.
_RC_ATTN_SPEC = importlib.util.spec_from_file_location(
    "run_residue_classify_attn",
    os.path.join(_THIS_DIR, "run_residue_classify_attn.py"),
)
rc_attn = importlib.util.module_from_spec(_RC_ATTN_SPEC)
sys.modules[_RC_ATTN_SPEC.name] = rc_attn
_RC_ATTN_SPEC.loader.exec_module(rc_attn)

# Cached-feature dataset / collator (used when cfg.data.use_cache=true). Loaded
# the same way as anchor_free_components.py for the same dash-in-dirname reason.
_CACHED_DS_SPEC = importlib.util.spec_from_file_location(
    "cached_dataset",
    os.path.join(_THIS_DIR, "cached_dataset.py"),
)
cached_ds_mod = importlib.util.module_from_spec(_CACHED_DS_SPEC)
sys.modules[_CACHED_DS_SPEC.name] = cached_ds_mod
_CACHED_DS_SPEC.loader.exec_module(cached_ds_mod)

# ProtST shared infrastructure
import script.run_residue_classify_raw as _shared  # noqa: E402
from script.run_region_contrast import (  # noqa: E402
    RegionContrastDataset,
    find_resume_checkpoint,
    load_config,
    load_protst_checkpoint,
    set_seed,
)
from script.run_residue_classify import (  # noqa: E402
    FiLMInteraction,  # noqa: F401  (kept for reference / config parity)
    is_main_process,
    masked_bce_with_auto_pos_weight,
    setup_distributed,
    soft_iou_loss,
)
from torchdrug import core  # noqa: E402

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


class TexPatAFModel(rc_attn.ResidueClassifyModelAttn):
    """ResidueClassifyModelAttn + optional AdaLN-zero + optional AnchorFreeAuxHead.

    When both ``use_adaln_zero`` and ``use_anchor_free`` are ``False`` the
    forward path is byte-equivalent to ``ResidueClassifyModelAttn`` and the
    extra modules are not instantiated at all (the total trainable parameter
    count is identical to the baseline, satisfying the backward-compat
    contract in Done When #3).

    When either flag is set:
      * ``adaln_fusion`` (an :class:`AdaLNZeroFusion`) is inserted in the
        padded ``[B, L_max, D]`` stage, right after the cross-attention block
        and before the conv tower. ``alpha`` is zero-initialised so the layer
        is identity at construction.
      * ``anchor_free_aux_head`` (an :class:`AnchorFreeAuxHead`) reads the
        final flat ``[N_total, D]`` features (the same features that the
        ProtST classifier consumes) and emits three parallel logits.

    The ``forward`` always returns ``(logit, num_residues, af_output)`` —
    when anchor-free is disabled, ``af_output`` is ``None``.
    """

    def __init__(
        self,
        protein_model,
        text_encoder,
        proj_dim: int = 512,
        num_attn_heads: int = 4,
        conv_layers: int = 2,
        conv_kernel: int = 7,
        use_film: bool = True,
        use_xattn: bool = True,
        use_conv: bool = True,
        *,
        use_adaln_zero: bool = False,
        use_adaln_pre_xattn: bool = False,
        use_anchor_free: bool = False,
        af_hidden_dim: int = 256,
    ) -> None:
        super().__init__(
            protein_model=protein_model,
            text_encoder=text_encoder,
            proj_dim=proj_dim,
            num_attn_heads=num_attn_heads,
            conv_layers=conv_layers,
            conv_kernel=conv_kernel,
            use_film=use_film,
            use_xattn=use_xattn,
            use_conv=use_conv,
        )
        self.use_adaln_zero = bool(use_adaln_zero)
        self.use_adaln_pre_xattn = bool(use_adaln_pre_xattn)
        self.use_anchor_free = bool(use_anchor_free)
        self.proj_dim = int(proj_dim)

        # AdaLN takes pooled text dim as conditioning. ProtST's TextEncoder
        # projects pooled text to ``proj_dim`` (= residue feature dim), so the
        # fusion's two operating dims are identical.
        # ``adaln_fusion`` is the post-cross-attention AdaLN-zero module
        # (residual modulation on post-mixed features).
        self.adaln_fusion = (
            afc.AdaLNZeroFusion(residue_dim=proj_dim, text_dim=proj_dim)
            if self.use_adaln_zero
            else None
        )
        # ``adaln_pre_xattn_fusion`` is an alternative AdaLN-zero placed at the
        # FiLM's natural position (right after projection, BEFORE cross-attention).
        # Typically paired with use_film=False to ablate "AdaLN replaces FiLM".
        self.adaln_pre_xattn_fusion = (
            afc.AdaLNZeroFusion(residue_dim=proj_dim, text_dim=proj_dim)
            if self.use_adaln_pre_xattn
            else None
        )
        self.anchor_free_aux_head = (
            afc.AnchorFreeAuxHead(embedding_dim=proj_dim, hidden_dim=af_hidden_dim)
            if self.use_anchor_free
            else None
        )

    # The parent forward is reproduced here with two minimal insertion
    # points (AdaLN after cross-attention; AnchorFreeAuxHead after the conv
    # tower, on the flat features just before classify). Keeping the rest
    # byte-identical to the parent avoids drifting from the well-tuned
    # baseline implementation.
    #
    # forward dispatches to cached vs live mode based on kwargs — this lets
    # the DDP wrapper transparently route either kind of batch through the
    # same ``model(**kwargs)`` call site without bypassing DDP's autograd
    # hooks (which would happen if we called ``model.module.forward_cached``
    # directly).
    def forward(
        self,
        graph=None,
        text_ids=None,
        *,
        residue_feature=None,
        num_residues=None,
        text_feature=None,
        text_token_feature=None,
        text_token_mask=None,
    ):
        if residue_feature is not None:
            return self.forward_cached(
                residue_feature=residue_feature,
                num_residues=num_residues,
                text_feature=text_feature,
                text_token_feature=text_token_feature,
                text_token_mask=text_token_mask,
            )
        if graph is None or text_ids is None:
            raise ValueError(
                "TexPatAFModel.forward needs either live (graph, text_ids) or "
                "cached (residue_feature, num_residues, text_feature, "
                "text_token_feature, text_token_mask) inputs."
            )
        prot_out = self.protein_model(graph, graph.residue_feature.float())
        residue_feature = prot_out["residue_feature"]
        num_residues = graph.num_residues.to(residue_feature.device)

        if residue_feature.shape[0] != int(num_residues.sum().item()):
            raise RuntimeError(
                f"residue_feature rows ({residue_feature.shape[0]}) != "
                f"sum(num_residues) ({int(num_residues.sum().item())}). "
                f"Check max_seq_len <= 1022 in config."
            )

        text_pooled, text_token_hidden, text_content_mask = self.text_encoder(
            text_ids, return_tokens=True,
        )

        return self._run_head(
            residue_feature=residue_feature,
            num_residues=num_residues,
            text_pooled=text_pooled,
            text_token_hidden=text_token_hidden,
            text_content_mask=text_content_mask,
        )

    def forward_cached(
        self,
        *,
        residue_feature: torch.Tensor,
        num_residues: torch.Tensor,
        text_feature: torch.Tensor,
        text_token_feature: torch.Tensor,
        text_token_mask: torch.Tensor,
    ):
        """Cached-feature forward. Skips frozen encoder calls.

        Inputs come from the packed ProtST feature cache (built by
        ``tex2pat-pylate``'s cache producer) — see ``cached_dataset.py``.
        The downstream layers (FiLM / Cross-Attention / AdaLN / Conv /
        classifier / Anchor-Free) are byte-identical to the live ``forward``
        path, so a checkpoint trained in cached mode is interchangeable with
        one trained in live mode (and vice versa).

        Parameters
        ----------
        residue_feature : torch.Tensor
            Packed ``[N_total, D]`` residue features from the frozen ProtST
            ESM2 encoder (post-projection to ``proj_dim``).
        num_residues : torch.Tensor
            Long ``[B]`` per-sample residue counts.
        text_feature : torch.Tensor
            Pooled ``[B, D]`` text features (post ``text_mlp``).
        text_token_feature : torch.Tensor
            Padded ``[B, T_max, 768]`` BERT token features (pre ``text_mlp``;
            raw ``last_hidden_state``).
        text_token_mask : torch.Tensor
            Bool ``[B, T_max]`` content mask (``True`` for real tokens, excludes
            ``[CLS]/[SEP]/[PAD]``).
        """

        if residue_feature.shape[0] != int(num_residues.sum().item()):
            raise RuntimeError(
                f"cached residue_feature rows ({residue_feature.shape[0]}) != "
                f"sum(num_residues) ({int(num_residues.sum().item())})."
            )
        return self._run_head(
            residue_feature=residue_feature,
            num_residues=num_residues.to(residue_feature.device),
            text_pooled=text_feature,
            text_token_hidden=text_token_feature,
            text_content_mask=text_token_mask,
        )

    def _run_head(
        self,
        *,
        residue_feature: torch.Tensor,
        num_residues: torch.Tensor,
        text_pooled: torch.Tensor,
        text_token_hidden: torch.Tensor,
        text_content_mask: torch.Tensor,
    ):
        """Shared head computation used by both ``forward`` and ``forward_cached``.

        The body is byte-equivalent to the parent ``ResidueClassifyModelAttn``
        forward, with two TexPat-AF insertion points: AdaLN after cross-
        attention and AnchorFreeAuxHead on the final flat features.
        """

        if self.use_film:
            text_per_residue = text_pooled.repeat_interleave(num_residues, dim=0)
            h_flat = self.film(residue_feature, text_per_residue)
        else:
            h_flat = residue_feature

        h_padded, residue_mask = self._pad_residues(h_flat, num_residues)
        h_padded = h_padded * residue_mask.unsqueeze(-1).to(h_padded.dtype)

        # --- Pre-cross-attention AdaLN-zero (FiLM-position alternative) ---
        # Active when ``use_adaln_pre_xattn=True``. Typically paired with
        # ``use_film=False`` to ablate "AdaLN replaces FiLM": this AdaLN sits
        # at FiLM's natural position (right after projection, before cross-
        # attention) and provides text-conditioned scale/shift on LN-stabilized
        # residue features.
        if self.adaln_pre_xattn_fusion is not None:
            h_padded = self.adaln_pre_xattn_fusion(
                h_padded, text_pooled, residue_mask=residue_mask,
            )

        if self.use_xattn:
            text_kv = self.text_token_proj(text_token_hidden)
            key_padding_mask = ~text_content_mask
            xattn_out, _ = self.xattn(
                query=h_padded, key=text_kv, value=text_kv,
                key_padding_mask=key_padding_mask, need_weights=False,
            )
            xattn_out = xattn_out * residue_mask.unsqueeze(-1).to(xattn_out.dtype)
            h_padded = self.xattn_ln(h_padded + xattn_out)

        # --- Post-cross-attention AdaLN-zero residual ---
        # Active when ``use_adaln_zero=True``. Refines features after the
        # token-level interaction; can co-exist with ``adaln_pre_xattn_fusion``
        # for a "double AdaLN" ablation variant.
        if self.adaln_fusion is not None:
            h_padded = self.adaln_fusion(h_padded, text_pooled, residue_mask=residue_mask)

        if self.use_conv:
            conv_out = self.conv_tower(h_padded.transpose(1, 2)).transpose(1, 2)
            conv_out = conv_out * residue_mask.unsqueeze(-1).to(conv_out.dtype)
            h_padded = self.conv_ln(h_padded + conv_out)

        h_flat = self._unpad_residues(h_padded, num_residues)
        logit = self.classify(h_flat).squeeze(-1)

        af_output = None
        if self.anchor_free_aux_head is not None:
            af_output = self.anchor_free_aux_head(h_flat)

        return logit, num_residues, af_output


# --------------------------------------------------------------------------
# Build model + warm-start
# --------------------------------------------------------------------------


def _validate_warm_start_required(cfg) -> str | None:
    """Return the resolved init_checkpoint path, or raise if required and missing."""

    head_cfg = cfg.get("head", {}) or {}
    train_cfg = cfg.get("train", {}) or {}
    use_adaln = bool(head_cfg.get("use_adaln_zero", False))
    use_adaln_pre = bool(head_cfg.get("use_adaln_pre_xattn", False))
    use_af = bool(head_cfg.get("use_anchor_free", False))
    freeze_stage1 = bool(train_cfg.get("freeze_backbone_stage1", True))
    init_ckpt = train_cfg.get("init_checkpoint", None)

    # Warm-start is required only when (1) any new head module is enabled AND
    # (2) Stage-1 freeze is on (so the rest of the model must come from a
    # warm-start ckpt). For from-scratch training (freeze_stage1=False), the
    # whole model trains, so warm-start is optional.
    needs_warm_start = (use_adaln or use_adaln_pre or use_af) and freeze_stage1
    if needs_warm_start and not init_ckpt:
        raise ValueError(
            "TexPat-AF requires train.init_checkpoint to be set when any "
            "new head (use_adaln_zero / use_adaln_pre_xattn / use_anchor_free) "
            "is enabled together with freeze_backbone_stage1=True. Provide a "
            "pretrained attention baseline checkpoint or set "
            "freeze_backbone_stage1=False for from-scratch joint training."
        )
    if not init_ckpt:
        return None
    init_path = os.path.expanduser(str(init_ckpt))
    if not os.path.exists(init_path):
        raise FileNotFoundError(
            f"train.init_checkpoint does not exist: {init_path}"
        )
    return init_path


def _load_warm_start_state(model: nn.Module, ckpt_path: str) -> None:
    """Load a baseline attention checkpoint with strict=False, logging diff."""

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    # Strip "module." prefix if the ckpt was saved through DDP wrapping
    state = {
        (key[len("module."):] if key.startswith("module.") else key): value
        for key, value in state.items()
    }

    missing, unexpected = model.load_state_dict(state, strict=False)

    logger.info("Warm-start: loaded checkpoint %s", ckpt_path)
    logger.info("  loaded keys: %d", len(state) - len(unexpected))
    if missing:
        head_missing = [
            key for key in missing
            if key.startswith("adaln_fusion.")
            or key.startswith("adaln_pre_xattn_fusion.")
            or key.startswith("anchor_free_aux_head.")
        ]
        other_missing = [key for key in missing if key not in head_missing]
        logger.info(
            "  missing keys (expected for new heads): %d (adaln/af) + %d (other)",
            len(head_missing), len(other_missing),
        )
        if other_missing:
            logger.warning(
                "  unexpected missing keys (NOT new heads): %s",
                other_missing[:10],
            )
    if unexpected:
        logger.warning(
            "  unexpected keys in checkpoint (model has no such param): %d  e.g. %s",
            len(unexpected), unexpected[:5],
        )


def build_model_attn_af(cfg, device):
    """Build TexPatAFModel from config. Replaces ``_shared.build_model_raw``."""

    protein_model = core.Configurable.load_config_dict(cfg.protein_model)
    text_encoder = rc_attn.TextEncoderWithTokens(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )

    head_cfg = cfg.get("head", {}) or {}
    train_cfg = cfg.get("train", {}) or {}
    model = TexPatAFModel(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        num_attn_heads=int(head_cfg.get("num_attn_heads", 4)),
        conv_layers=int(head_cfg.get("conv_layers", 2)),
        conv_kernel=int(head_cfg.get("conv_kernel", 7)),
        use_film=bool(head_cfg.get("use_film", True)),
        use_xattn=bool(head_cfg.get("use_xattn", True)),
        use_conv=bool(head_cfg.get("use_conv", True)),
        use_adaln_zero=bool(head_cfg.get("use_adaln_zero", False)),
        use_adaln_pre_xattn=bool(head_cfg.get("use_adaln_pre_xattn", False)),
        use_anchor_free=bool(head_cfg.get("use_anchor_free", False)),
        af_hidden_dim=int(head_cfg.get("af_hidden_dim", 256)),
    )

    if cfg.get("protst_checkpoint"):
        load_protst_checkpoint(model, os.path.expanduser(cfg.protst_checkpoint))

    # Raw text encoder support: load HF PubMedBERT weights into text_encoder.bert
    # when ``raw_text_model_path`` is set. Used for backbone ablation runs that
    # avoid any ProtST contrastive overlay (paired with protst_checkpoint=null).
    raw_text_path = cfg.get("raw_text_model_path")
    if raw_text_path:
        raw_text_path = os.path.expanduser(raw_text_path)
        sft_path = os.path.join(raw_text_path, "model.safetensors")
        if os.path.exists(sft_path):
            from safetensors.torch import load_file as _load_sft
            state = _load_sft(sft_path)
        else:
            bin_path = os.path.join(raw_text_path, "pytorch_model.bin")
            if not os.path.exists(bin_path):
                raise FileNotFoundError(
                    f"No model.safetensors or pytorch_model.bin under {raw_text_path}"
                )
            state = torch.load(bin_path, map_location="cpu")
        missing, unexpected = model.text_encoder.bert.load_state_dict(
            state, strict=False,
        )
        logger.info(
            "Loaded raw PubMedBERT into text_encoder.bert: missing=%d unexpected=%d",
            len(missing), len(unexpected),
        )

    init_path = _validate_warm_start_required(cfg)
    if init_path is not None:
        _load_warm_start_state(model, init_path)

    # Always freeze encoders (matches baseline).
    for p in model.protein_model.parameters():
        p.requires_grad = False
    for p in model.text_encoder.parameters():
        p.requires_grad = False

    use_adaln = bool(head_cfg.get("use_adaln_zero", False))
    use_adaln_pre = bool(head_cfg.get("use_adaln_pre_xattn", False))
    use_af = bool(head_cfg.get("use_anchor_free", False))
    freeze_stage1 = bool(train_cfg.get("freeze_backbone_stage1", True))

    if (use_adaln or use_adaln_pre or use_af) and freeze_stage1:
        _freeze_backbone_stage1(model)

    if is_main_process():
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(
            "TexPatAFModel: trainable=%.3fM / total=%.2fM (%.2f%%); "
            "use_adaln_zero=%s use_adaln_pre_xattn=%s use_anchor_free=%s",
            trainable / 1e6, total / 1e6, 100.0 * trainable / total,
            use_adaln, use_adaln_pre, use_af,
        )
        by_group = _named_param_groups_breakdown(model)
        for group_name, count in by_group.items():
            logger.info("    %-24s %.3fM (%d tensors)", group_name, count[0] / 1e6, count[1])

    return model.to(device)


def _freeze_backbone_stage1(model: TexPatAFModel) -> None:
    """Stage-1 freeze: keep AdaLN modules + anchor_free_aux_head trainable.

    Both AdaLN positions (``adaln_fusion`` post-xattn and
    ``adaln_pre_xattn_fusion`` pre-xattn) are kept trainable when the
    corresponding flags are set; the rest of the model is frozen.
    """

    keep_prefixes = (
        "adaln_fusion.",
        "adaln_pre_xattn_fusion.",
        "anchor_free_aux_head.",
    )
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in keep_prefixes):
            param.requires_grad = True
        else:
            param.requires_grad = False
    if is_main_process():
        logger.info(
            "Stage 1 freeze: kept trainable = %s; froze rest of model.",
            keep_prefixes,
        )


def _named_param_groups_breakdown(model: nn.Module) -> dict[str, tuple[int, int]]:
    """Per-prefix (numel, count) summary of trainable parameters for logging."""

    buckets = {
        "protein_model": ("protein_model.",),
        "text_encoder": ("text_encoder.",),
        "film": ("film.",),
        "text_token_proj": ("text_token_proj.",),
        "adaln_pre_xattn_fusion": ("adaln_pre_xattn_fusion.",),
        "xattn (+ln)": ("xattn.", "xattn_ln."),
        "conv (+ln)": ("conv_tower.", "conv_ln."),
        "classify": ("classify.",),
        "adaln_fusion": ("adaln_fusion.",),
        "anchor_free_aux_head": ("anchor_free_aux_head.",),
    }
    out: dict[str, tuple[int, int]] = {}
    for label, prefixes in buckets.items():
        total = 0
        count = 0
        for name, param in model.named_parameters():
            if param.requires_grad and any(name.startswith(prefix) for prefix in prefixes):
                total += int(param.numel())
                count += 1
        if total > 0:
            out[label] = (total, count)
    return out


# --------------------------------------------------------------------------
# Optimizer with parameter groups
# --------------------------------------------------------------------------


def build_optimizer_attn_af(model: nn.Module, cfg):
    """Optimizer with two groups when AdaLN is enabled: AF lr / AdaLN lr/5.

    When ``use_adaln_zero=False`` (or both head flags off) this reduces to a
    single param group with the base lr, identical to ``build_optimizer`` in
    the baseline pipeline.
    """

    base_lr = float(cfg.optimizer.lr)
    weight_decay = float(cfg.optimizer.get("weight_decay", 0.01))

    head_cfg = cfg.get("head", {}) or {}
    use_adaln = bool(head_cfg.get("use_adaln_zero", False))

    # Iterate ONCE, classifying by prefix.
    adaln_params: list[torch.nn.Parameter] = []
    other_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("adaln_fusion."):
            adaln_params.append(param)
        else:
            other_params.append(param)

    if use_adaln and adaln_params:
        adaln_lr = base_lr / 5.0
        param_groups = [
            {"params": other_params, "lr": base_lr, "weight_decay": weight_decay,
             "group_name": "default"},
            {"params": adaln_params, "lr": adaln_lr, "weight_decay": weight_decay,
             "group_name": "adaln_fusion"},
        ]
        if is_main_process():
            logger.info(
                "Optimizer: 2 param groups. default lr=%.1e (%d tensors)  adaln lr=%.1e (%d tensors)",
                base_lr, len(other_params), adaln_lr, len(adaln_params),
            )
        return torch.optim.AdamW(param_groups)

    # Single-group fallback (baseline mode or no AdaLN).
    trainable = [p for p in model.parameters() if p.requires_grad]
    if is_main_process():
        logger.info("Optimizer: 1 param group  lr=%.1e  (%d tensors)",
                    base_lr, len(trainable))
    return torch.optim.AdamW(trainable, lr=base_lr, weight_decay=weight_decay)


# --------------------------------------------------------------------------
# Composite loss step + train loop
# --------------------------------------------------------------------------


def _af_loss_weights_from_cfg(cfg) -> dict[str, float]:
    head_cfg = cfg.get("head", {}) or {}
    return {
        "start_weight": float(head_cfg.get("af_start_weight", 0.5)),
        "end_weight": float(head_cfg.get("af_end_weight", 0.5)),
        "length_weight": float(head_cfg.get("af_length_weight", 0.1)),
        "focal_gamma": float(head_cfg.get("af_focal_gamma", 2.0)),
        "boundary_sigma": float(head_cfg.get("af_boundary_sigma", 2.0)),
    }


def _af_decode_kwargs_from_cfg(cfg) -> dict:
    head_cfg = cfg.get("head", {}) or {}
    return {
        "length_method": str(head_cfg.get("af_decode_method", "both")),
        "start_threshold": float(head_cfg.get("af_start_threshold", 0.3)),
        "end_threshold": float(head_cfg.get("af_end_threshold", 0.3)),
        "max_start_positions": int(head_cfg.get("af_max_start_positions", 32)),
        "max_end_positions_per_start": int(head_cfg.get("af_max_end_positions_per_start", 8)),
        "max_candidates_before_nms": 256,
        "top_k": int(head_cfg.get("af_top_k", 10)),
        "nms_iou_threshold": float(head_cfg.get("af_nms_iou", 0.5)),
        "min_span_length": int(head_cfg.get("af_min_span_length", 5)),
        "max_span_length": int(head_cfg.get("af_max_span_length", 500)),
    }


def _unpack_batch_for_forward(batch: dict, device, *, use_cache: bool) -> dict:
    """Translate a batch dict (live or cached) into uniform forward kwargs.

    Returns a dict with keys ``forward_kwargs`` (dict to splat into
    ``model(...)``), ``region_mask_flat`` (gpu tensor, **may be None** for
    eval batches that lack a residue-level GT mask), and ``batch_size`` (int).
    Used by both the train and eval loops so the only divergence between
    live and cached modes lives in this one helper.

    ``region_mask_flat`` is required only by the training loss path. The eval
    loop ignores it (it builds gold masks per-sample from meta ``start``/``end``
    via ``build_sample_prediction``), so we don't fail if it's absent — the
    ProtST live eval collate ``collate_valid_batch`` does not produce it.
    """

    region_tensor = batch.get("region_mask_flat")
    region_mask_flat = (
        region_tensor.to(device, non_blocking=True)
        if region_tensor is not None
        else None
    )
    if use_cache:
        forward_kwargs = {
            "residue_feature": batch["residue_feature"].to(device, non_blocking=True),
            "num_residues": batch["num_residues"].to(device, non_blocking=True),
            "text_feature": batch["text_feature"].to(device, non_blocking=True),
            "text_token_feature": batch["text_token_feature"].to(device, non_blocking=True),
            "text_token_mask": batch["text_token_mask"].to(device, non_blocking=True),
        }
        batch_size = int(forward_kwargs["num_residues"].shape[0])
    else:
        graph = batch["graph"].to(device)
        text_ids = batch["text_ids"].to(device)
        forward_kwargs = {"graph": graph, "text_ids": text_ids}
        batch_size = int(graph.batch_size)
    return {
        "forward_kwargs": forward_kwargs,
        "region_mask_flat": region_mask_flat,
        "batch_size": batch_size,
    }


def train_one_epoch_with_metric_eval_af(
    model, raw_model, loader, optimizer, epoch, cfg, device,
    output_dir, save_every_steps, eval_fn=None, start_step=0,
    aux_iou_weight=0.0, use_cache: bool = False,
):
    """Equivalent to ``_shared.train_one_epoch_with_metric_eval`` but consumes
    the 3-tuple ``(logit, num_residues, af_output)`` forward and applies the
    composite TexPat-AF loss. When ``af_output`` is ``None`` the composite
    reduces to the plain ProtST BCE+soft_iou term.

    When ``use_cache=True`` the batch is read from the packed feature cache;
    the frozen ESM-2/PubMedBERT encoders are skipped via ``forward_cached``.
    """

    model.train()
    if not use_cache:
        raw_model.protein_model.eval()
        raw_model.text_encoder.eval()

    loss_weights = _af_loss_weights_from_cfg(cfg)
    use_af = raw_model.anchor_free_aux_head is not None

    total_loss = 0.0
    total_bce = 0.0
    total_iou = 0.0
    total_start = 0.0
    total_end = 0.0
    total_length = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} train", ncols=120,
                disable=not is_main_process())

    for step, batch in enumerate(pbar):
        if step < start_step:
            continue
        optimizer.zero_grad()

        unpacked = _unpack_batch_for_forward(batch, device, use_cache=use_cache)
        region_mask_flat = unpacked["region_mask_flat"]
        bs = unpacked["batch_size"]

        forward_out = model(**unpacked["forward_kwargs"])
        # TexPatAFModel always returns 3-tuple; defensively unpack for safety.
        if len(forward_out) == 3:
            logit, num_residues, af_output = forward_out
        else:
            logit, num_residues = forward_out
            af_output = None

        af_loss_out = afc.compute_af_composite_loss(
            in_span_logit=logit,
            region_mask_flat=region_mask_flat,
            num_residues=num_residues,
            anchor_free_output=af_output if use_af else None,
            masked_bce_fn=masked_bce_with_auto_pos_weight,
            soft_iou_fn=soft_iou_loss,
            aux_iou_weight=aux_iou_weight,
            **loss_weights,
        )
        loss = af_loss_out.total

        loss.backward()
        if cfg.get("max_grad_norm", 0) > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
        optimizer.step()

        total_loss += loss.item() * bs
        total_bce += float(af_loss_out.in_span_bce.item()) * bs
        total_iou += float(af_loss_out.soft_iou.item()) * bs
        total_start += float(af_loss_out.start_focal.item()) * bs
        total_end += float(af_loss_out.end_focal.item()) * bs
        total_length += float(af_loss_out.length_l1.item()) * bs
        total_samples += bs

        with torch.no_grad():
            pred = (torch.sigmoid(logit) > 0.5).float()
            acc = (pred == region_mask_flat).float().mean().item()
            pos_rate = region_mask_flat.mean().item()

        postfix = {
            "loss": f"{loss.item():.4f}",
            "bce": f"{af_loss_out.in_span_bce.item():.4f}",
            "iou": f"{af_loss_out.soft_iou.item():.4f}",
            "acc": f"{acc:.3f}",
            "p": f"{pos_rate:.2f}",
        }
        if use_af:
            postfix["start"] = f"{af_loss_out.start_focal.item():.3f}"
            postfix["end"] = f"{af_loss_out.end_focal.item():.3f}"
            postfix["len"] = f"{af_loss_out.length_l1.item():.3f}"
        pbar.set_postfix(**postfix)

        if save_every_steps > 0 and (step + 1) % save_every_steps == 0:
            ckpt_name = f"ckpt_ep{epoch}_step{step + 1}"
            ckpt_path = output_dir / f"{ckpt_name}.pth"
            if is_main_process():
                torch.save({"epoch": epoch, "step": step + 1,
                            "model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict()}, ckpt_path)
                logger.info("Saved %s  (loss=%.4f  bce=%.4f)",
                            ckpt_name, loss.item(), af_loss_out.in_span_bce.item())

            if dist.is_initialized():
                dist.barrier()
            if eval_fn is not None:
                model.eval()
                raw_model.eval()
                eval_fn(str(ckpt_path), ckpt_name)
                model.train()
                if not use_cache:
                    raw_model.protein_model.eval()
                    raw_model.text_encoder.eval()
            if dist.is_initialized():
                dist.barrier()

    pbar.close()
    n = max(total_samples, 1)
    return (
        total_loss / n,
        total_bce / n,
        total_iou / n,
        total_start / n,
        total_end / n,
        total_length / n,
    )


# --------------------------------------------------------------------------
# Metric eval (extends _shared.run_metric_eval_distributed)
# --------------------------------------------------------------------------


def _af_decode_for_batch(
    raw_model,
    logit,
    num_residues,
    af_output,
    decode_kwargs,
):
    """Run anchor-free decoding for one batch when af_output is available."""

    if af_output is None:
        return None, None
    decoded, fallback = afc.decode_spans_anchor_free(
        in_span_logit_flat=logit,
        af_output=af_output,
        num_residues=num_residues,
        **decode_kwargs,
    )
    return decoded, fallback


def run_metric_eval_distributed_af(
    model, raw_model, valid_ds, eval_loader_factory,
    ckpt_path, ckpt_name, eval_cfg, eval_dir, device,
    rank, world_size, distributed,
    *, use_af: bool, af_decode_kwargs: dict,
    sw_window_sizes: tuple, use_cache: bool = False,
):
    """Distributed eval that *also* emits af_* / sw_* metrics when AF is on.

    Mirrors ``_shared.run_metric_eval_distributed`` for the standard ProtST
    metrics, then (when ``use_af=True``) folds in anchor-free / sliding-window
    aggregations using the same checkpoint.
    """

    from collections import defaultdict

    from metrics import (  # noqa: E402
        build_sample_prediction,
        compute_binary_auroc,
        compute_binary_f1,
    )

    if rank == 0:
        logger.info("[eval] %s: %d samples, %d ranks", ckpt_name, len(valid_ds), world_size)

    indices = list(range(rank, len(valid_ds), world_size))
    subset = Subset(valid_ds, indices)
    loader = eval_loader_factory(subset)

    sample_dicts_local: list[dict] = []
    flat_logits_chunks: list[torch.Tensor] = []
    flat_targets_chunks: list[torch.Tensor] = []
    af_predictions_local: list = []
    sw_inputs_local: list[dict] = []

    t0 = time.time()
    with torch.no_grad():
        pbar = tqdm(loader, desc=f"  eval {ckpt_name}[r{rank}]", ncols=120,
                    disable=rank != 0)
        for batch in pbar:
            unpacked = _unpack_batch_for_forward(batch, device, use_cache=use_cache)
            forward_out = raw_model(**unpacked["forward_kwargs"])
            if len(forward_out) == 3:
                logit, num_residues, af_output = forward_out
            else:
                logit, num_residues = forward_out
                af_output = None

            decoded_batch = None
            fallback_batch = None
            if use_af and af_output is not None:
                decoded_batch, fallback_batch = afc.decode_spans_anchor_free(
                    in_span_logit_flat=logit,
                    af_output=af_output,
                    num_residues=num_residues,
                    **af_decode_kwargs,
                )

            offset = 0
            for i, n in enumerate(num_residues.tolist()):
                sample_logits = logit[offset:offset + n].detach()
                meta = batch["metas"][i]
                gold_start = int(meta["start"])
                gold_end = int(meta["end"])
                valid_mask = torch.ones(n, dtype=torch.bool, device=device)

                sp = build_sample_prediction(
                    sample_id=meta["sample_id"],
                    protein_id=meta["protein_id"],
                    interpro_id=meta["interpro_id"],
                    kind=meta["kind"],
                    site_type=meta["site_type"],
                    residue_scores=sample_logits,
                    valid_mask=valid_mask,
                    span_start0=gold_start,
                    span_end0=gold_end,
                    top_k=eval_cfg["top_k"],
                    threshold=eval_cfg["threshold"],
                    smoothing_kernel_size=eval_cfg["smoothing"],
                )
                sample_dicts_local.append({
                    field: getattr(sp, field) for field in (
                        "sample_id", "protein_id", "interpro_id", "kind", "site_type",
                        "sequence_length", "gold_span", "predicted_span",
                        "top1_iou", "hit_at_1", "hit_at_k", "hit_at_k_overlap",
                        "hit_at_k_iou_0_7", "best_iou_at_k", "topk_avg_iou",
                        "positive_mean_score", "background_mean_score",
                    )
                })

                flat_logits_chunks.append(sample_logits.float().cpu())
                target = torch.zeros(n, dtype=torch.float)
                target[gold_start:gold_end] = 1.0
                flat_targets_chunks.append(target)

                if use_af and decoded_batch is not None:
                    af_pred = afc.build_anchor_free_sample_prediction(
                        sample_id=meta["sample_id"],
                        kind=meta["kind"],
                        site_type=meta.get("site_type", ""),
                        sequence_length=n,
                        gold_span=(gold_start, gold_end),
                        decoded_spans=decoded_batch[i],
                        used_fallback=bool(fallback_batch[i]) if fallback_batch else False,
                        top_k=eval_cfg["top_k"],
                    )
                    af_predictions_local.append(af_pred)
                    sw_inputs_local.append({
                        "in_span_probs": torch.sigmoid(sample_logits).float().cpu(),
                        "gold_span": (gold_start, gold_end),
                        "sequence_length": int(n),
                        "kind": meta["kind"],
                    })

                offset += n
        pbar.close()

    flat_logits_local = (torch.cat(flat_logits_chunks)
                         if flat_logits_chunks else torch.empty(0))
    flat_targets_local = (torch.cat(flat_targets_chunks)
                          if flat_targets_chunks else torch.empty(0))

    if distributed:
        gathered_preds = [None] * world_size if rank == 0 else None
        dist.gather_object(sample_dicts_local, gathered_preds, dst=0)
        gathered_logits = [None] * world_size if rank == 0 else None
        dist.gather_object(flat_logits_local, gathered_logits, dst=0)
        gathered_targets = [None] * world_size if rank == 0 else None
        dist.gather_object(flat_targets_local, gathered_targets, dst=0)
        gathered_af = [None] * world_size if rank == 0 else None
        dist.gather_object(af_predictions_local, gathered_af, dst=0)
        gathered_sw = [None] * world_size if rank == 0 else None
        dist.gather_object(sw_inputs_local, gathered_sw, dst=0)
        if rank == 0:
            all_dicts: list[dict] = []
            for chunk in gathered_preds:
                all_dicts.extend(chunk)
            all_logits = torch.cat([t for t in gathered_logits])
            all_targets = torch.cat([t for t in gathered_targets])
            all_af = []
            for chunk in gathered_af:
                all_af.extend(chunk)
            all_sw = []
            for chunk in gathered_sw:
                all_sw.extend(chunk)
        else:
            return
    else:
        all_dicts = sample_dicts_local
        all_logits = flat_logits_local
        all_targets = flat_targets_local
        all_af = af_predictions_local
        all_sw = sw_inputs_local

    # Standard ProtST aggregation
    flat_probs = torch.sigmoid(all_logits)
    residue_auroc = compute_binary_auroc(flat_probs, all_targets)
    residue_f1 = compute_binary_f1(flat_probs, all_targets, threshold=eval_cfg["threshold"])

    def _mean(records, field, default=0.0):
        if not records:
            return default
        return sum(r[field] for r in records) / len(records)

    metrics = {
        "n_samples": len(all_dicts),
        "n_residues": int(all_logits.numel()),
        "n_positive_residues": int((all_targets == 1).sum().item()),
        "patch_iou": _mean(all_dicts, "top1_iou"),
        "hit_at_1": _mean(all_dicts, "hit_at_1"),
        "hit_at_k": _mean(all_dicts, "hit_at_k"),
        "best_iou_at_k": _mean(all_dicts, "best_iou_at_k"),
        "hit_at_k_overlap": _mean(all_dicts, "hit_at_k_overlap"),
        "hit_at_k_iou_0_7": _mean(all_dicts, "hit_at_k_iou_0_7"),
        "topk_avg_iou": _mean(all_dicts, "topk_avg_iou"),
        "positive_mean_score": _mean(all_dicts, "positive_mean_score"),
        "background_mean_score": _mean(all_dicts, "background_mean_score"),
        "score_gap": (
            _mean(all_dicts, "positive_mean_score")
            - _mean(all_dicts, "background_mean_score")
        ),
        "residue_auroc": residue_auroc,
        "residue_f1": residue_f1,
    }

    by_kind = defaultdict(list)
    for record in all_dicts:
        by_kind[record.get("kind", "")].append(record)
    for kind, recs in by_kind.items():
        if not kind:
            continue
        prefix = f"{kind}_"
        metrics[f"{prefix}n_samples"] = len(recs)
        metrics[f"{prefix}patch_iou"] = _mean(recs, "top1_iou")
        metrics[f"{prefix}hit_at_1"] = _mean(recs, "hit_at_1")
        metrics[f"{prefix}hit_at_k"] = _mean(recs, "hit_at_k")
        metrics[f"{prefix}best_iou_at_k"] = _mean(recs, "best_iou_at_k")

    if use_af and all_af:
        metrics.update(afc.summarize_anchor_free(all_af))
        metrics.update(afc.summarize_sliding_window(
            in_span_probs_per_sample=[item["in_span_probs"] for item in all_sw],
            gold_spans=[item["gold_span"] for item in all_sw],
            sequence_lengths=[item["sequence_length"] for item in all_sw],
            kinds=[item["kind"] for item in all_sw],
            window_sizes=sw_window_sizes,
            top_k=eval_cfg["top_k"],
        ))

    elapsed = time.time() - t0

    out_json = eval_dir / f"{ckpt_name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({
            "checkpoint": ckpt_path,
            "name": ckpt_name,
            "config": eval_cfg,
            "n_samples": len(all_dicts),
            "metrics": metrics,
            "elapsed_seconds": elapsed,
            "per_sample": all_dicts,
        }, f, indent=2, ensure_ascii=False)

    log_pieces = [
        f"patch_iou={metrics['patch_iou']:.4f}",
        f"hit@1={metrics['hit_at_1']:.4f}",
        f"hit@k={metrics['hit_at_k']:.4f}",
        f"auroc={metrics['residue_auroc']:.4f}",
        f"f1={metrics['residue_f1']:.4f}",
    ]
    if use_af and "af_patch_iou" in metrics:
        log_pieces.append(f"af_patch_iou={metrics['af_patch_iou']:.4f}")
        log_pieces.append(f"af_best@10={metrics['af_best_iou_in_top10']:.4f}")
        log_pieces.append(f"af_bnd_mae={metrics['af_boundary_mae']:.4f}")
        log_pieces.append(f"af_nofb={metrics['af_nonfallback_rate']:.4f}")
        log_pieces.append(f"sw_top1={metrics['sw_top1_iou_mean']:.4f}")
    logger.info("  eval %s: %s  (%.1fs)", ckpt_name, "  ".join(log_pieces), elapsed)


# --------------------------------------------------------------------------
# Main (TexPat-AF)
# --------------------------------------------------------------------------


def _resolve_eval_subset_indices(
    *, sid_jsonl: str, cache_source_jsonl: str,
) -> list[int]:
    """Build cache-index list from a sample_id-bearing jsonl.

    Reads every sample_id from ``sid_jsonl`` (e.g. ProtST's ``valid_5k.jsonl.gz``)
    and looks up each one's row index in ``cache_source_jsonl`` (the full jsonl
    the cache was packed from — cache_idx is row-aligned with this file). The
    returned list is sorted so the resulting ``Subset`` traverses the cache in
    shard order, which keeps shard-cache hits high.
    """

    def _open(path: str):
        return (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8")

    wanted_sids: set[str] = set()
    with _open(sid_jsonl) as fp:
        for line in fp:
            sid = json.loads(line).get("sample_id")
            if sid:
                wanted_sids.add(sid)
    if not wanted_sids:
        raise ValueError(f"No sample_id values read from {sid_jsonl}.")

    sid_to_cache_idx: dict[str, int] = {}
    with _open(cache_source_jsonl) as fp:
        for line_idx, line in enumerate(fp):
            sid = json.loads(line).get("sample_id")
            if sid in wanted_sids:
                sid_to_cache_idx[sid] = line_idx
                if len(sid_to_cache_idx) >= len(wanted_sids):
                    break

    if len(sid_to_cache_idx) < len(wanted_sids):
        unresolved = wanted_sids - sid_to_cache_idx.keys()
        raise RuntimeError(
            f"{len(unresolved)}/{len(wanted_sids)} sample_ids from {sid_jsonl} "
            f"were not found in {cache_source_jsonl}. Examples: "
            f"{[s[:16] + '..' for s in list(unresolved)[:5]]}"
        )
    return sorted(sid_to_cache_idx.values())


def main_attn_af() -> None:
    """Mirror of ``_shared.main`` extended for AdaLN + Anchor-Free TexPat-AF."""

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Match _shared.setup_distributed but bump the NCCL collective-op timeout
    # from the 30-min default to 60 min. Cached training under NFS occasionally
    # stalls on shard load when both ranks compete for IO; the longer timeout
    # gives time for the slower rank to catch up before NCCL aborts the world.
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        if not dist.is_initialized():
            dist.init_process_group("nccl", timeout=timedelta(minutes=60))
        torch.cuda.set_device(local_rank)
        distributed = True
    else:
        local_rank, rank, world_size, distributed = setup_distributed()
    set_seed(args.seed + rank)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    if not is_main_process():
        logging.getLogger().setLevel(logging.WARNING)

    output_dir = Path(cfg.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process():
        logger.info("Output: %s", output_dir)
        logger.info("Distributed: %s, world_size: %d", distributed, world_size)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # ---- Cache mode (skip frozen encoder forward by reading pre-computed
    # ProtST features from disk). Only legal when both encoders are frozen.
    data_cfg = cfg.get("data", {}) or {}
    use_cache = bool(data_cfg.get("use_cache", False))
    cache_dir = data_cfg.get("cache_dir")
    if use_cache:
        if not cache_dir:
            raise ValueError(
                "data.use_cache=true requires data.cache_dir to be set."
            )
        if not bool(cfg.get("freeze_protein_encoder", True)):
            raise ValueError(
                "data.use_cache=true is incompatible with "
                "freeze_protein_encoder=false (the cache is pre-computed; "
                "you cannot fine-tune the protein encoder from cached features). "
                "Switch to Stage 2 (live mode) by setting use_cache: false."
            )
        if not bool(cfg.get("freeze_text_encoder", True)):
            raise ValueError(
                "data.use_cache=true is incompatible with "
                "freeze_text_encoder=false (same reason as protein)."
            )
        if is_main_process():
            logger.info("Cached-feature mode ENABLED. cache_dir=%s", cache_dir)

    # ---- Model ----
    model = build_model_attn_af(cfg, device)
    tokenizer = model.text_encoder.tokenizer

    head_cfg = cfg.get("head", {}) or {}
    use_af = bool(head_cfg.get("use_anchor_free", False))
    sw_window_sizes = tuple(
        int(size) for size in head_cfg.get("af_sw_window_sizes", (15, 31, 63, 127, 255))
    )

    # In Stage 1 (freeze_backbone_stage1=true) only adaln_fusion +
    # anchor_free_aux_head are trainable, and every trainable param is touched
    # by the forward — so find_unused_parameters is wasted work (the DDP
    # reducer logs a "did not find any unused parameters" warning every step
    # and re-traverses the autograd graph, ≈50% backward overhead). We turn it
    # off when freezing is on, and only enable it for Stage 2 joint fine-tune
    # (where the in-span path may diverge from the AF path under certain loss
    # weight configs and could produce unused params).
    # Default ``True`` to match ``build_model_attn_af``'s default (line 466) —
    # the two must agree, otherwise the model is frozen but DDP still walks
    # the autograd graph for unused params every step (~50% backward waste).
    freeze_stage1 = bool(cfg.get("train", {}).get("freeze_backbone_stage1", True))
    use_find_unused = not freeze_stage1
    if distributed:
        model_dist = DDP(
            model,
            device_ids=[local_rank],
            find_unused_parameters=use_find_unused,
        )
        raw_model = model_dist.module
    else:
        model_dist = model
        raw_model = model
    if is_main_process():
        logger.info(
            "DDP: find_unused_parameters=%s (freeze_backbone_stage1=%s)",
            use_find_unused, freeze_stage1,
        )

    # ---- Train data ----
    if use_cache:
        train_ds = cached_ds_mod.PackedCachedDataset(cache_dir, split="train")
        train_sampler = cached_ds_mod.ShardLocalBatchSampler(
            train_ds, rank=rank, world_size=world_size,
            shuffle_within_shards=True, shuffle_shards=True,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_ds, batch_size=cfg.data.batch_size,
            sampler=train_sampler,
            num_workers=cfg.data.get("num_workers", 4),
            collate_fn=cached_ds_mod.cached_train_collate,
            drop_last=True, pin_memory=True,
        )
        if is_main_process():
            logger.info(
                "Train (cached): %d samples in cache, %d batches/rank, %d GPUs "
                "(effective batch=%d)",
                len(train_ds), len(train_loader), world_size,
                cfg.data.batch_size * world_size,
            )
    else:
        train_ds = RegionContrastDataset(
            cfg.data.train_file, cfg.data.get("max_seq_len", 1022),
            tokenizer, cfg.data.get("max_text_length", 128),
            max_samples=cfg.data.get("max_train_samples", 0),
        )
        train_sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
        train_loader = DataLoader(
            train_ds, batch_size=cfg.data.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=cfg.data.get("num_workers", 4),
            collate_fn=_shared.collate_residue_batch
            if hasattr(_shared, "collate_residue_batch")
            else __import__("script.run_residue_classify", fromlist=["collate_residue_batch"]).collate_residue_batch,
            drop_last=True, pin_memory=True,
        )
        if is_main_process():
            logger.info(
                "Train: %d samples, %d batches/rank, %d GPUs (effective batch=%d)",
                len(train_ds), len(train_loader), world_size,
                cfg.data.batch_size * world_size,
            )

    # ---- Optimizer ----
    optimizer = build_optimizer_attn_af(raw_model, cfg)

    # ---- Resume ----
    resume_epoch, resume_step = 0, 0
    if args.resume:
        ckpt_path, resume_epoch, resume_step = find_resume_checkpoint(output_dir)
        if ckpt_path is not None:
            ckpt_data = torch.load(ckpt_path, map_location=device, weights_only=False)
            raw_model.load_state_dict(ckpt_data["model"])
            if "optimizer" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer"])
            logger.info("Resume: loaded %s (epoch=%d, step=%d)",
                        ckpt_path.name, resume_epoch, resume_step)
            del ckpt_data
        else:
            logger.info("Resume: no validated checkpoint; training from scratch")

    # ---- Metric eval setup ----
    me_cfg = cfg.get("metric_eval", {}) or {}
    me_enabled = me_cfg.get("enabled", True)
    eval_top_k = int(me_cfg.get("top_k", 10))
    eval_threshold = float(me_cfg.get("threshold", 0.5))
    eval_smoothing = int(me_cfg.get("smoothing", 9))
    eval_max_samples = int(me_cfg.get("max_samples", 0))
    eval_batch_size = int(me_cfg.get("batch_size", cfg.data.get("val_batch_size", 16)))
    eval_num_workers = int(me_cfg.get("num_workers", 2))

    eval_dir = output_dir / "eval_results"
    if is_main_process():
        eval_dir.mkdir(parents=True, exist_ok=True)

    valid_ds = None
    if me_enabled:
        if use_cache:
            try:
                valid_ds = cached_ds_mod.PackedCachedDataset(cache_dir, split="valid")
            except FileNotFoundError as exc:
                if is_main_process():
                    logger.warning(
                        "Cached valid split not found (%s); skipping metric eval.", exc,
                    )
                valid_ds = None
            else:
                # Optional: align cached eval with the ProtST baseline's valid_5k by
                # selecting the exact sample_ids listed in ``eval_sample_id_file``.
                # The mapping sid → cache_idx is obtained by scanning the jsonl that
                # the cache was packed from (``eval_cache_source_jsonl``), since the
                # cache layout is row-aligned with that source.
                eval_sid_file = me_cfg.get("eval_sample_id_file")
                eval_cache_source_jsonl = me_cfg.get("eval_cache_source_jsonl")
                if eval_sid_file:
                    if not eval_cache_source_jsonl:
                        raise ValueError(
                            "metric_eval.eval_sample_id_file requires "
                            "metric_eval.eval_cache_source_jsonl (the full jsonl the "
                            "cache was packed from) to map sample_id → cache_idx."
                        )
                    indices = _resolve_eval_subset_indices(
                        sid_jsonl=eval_sid_file,
                        cache_source_jsonl=eval_cache_source_jsonl,
                    )
                    valid_ds = Subset(valid_ds, indices)
                    if is_main_process():
                        logger.info(
                            "Metric eval (cached, sid-aligned): %d samples from %s "
                            "(via %s)",
                            len(indices),
                            os.path.basename(eval_sid_file),
                            os.path.basename(eval_cache_source_jsonl),
                        )
                elif eval_max_samples and eval_max_samples > 0 and eval_max_samples < len(valid_ds):
                    valid_ds = Subset(valid_ds, list(range(eval_max_samples)))
                if is_main_process():
                    logger.info(
                        "Metric eval (cached): %d samples, top_k=%d, threshold=%.2f, smoothing=%d",
                        len(valid_ds), eval_top_k, eval_threshold, eval_smoothing,
                    )
        else:
            valid_file = cfg.data.get("valid_file")
            if valid_file:
                valid_ds = _shared.ResidueValidDataset(
                    valid_file,
                    max_seq_len=cfg.data.get("max_seq_len", 1022),
                    text_tokenizer=tokenizer,
                    max_text_length=cfg.data.get("max_text_length", 128),
                    max_samples=eval_max_samples,
                    seed=args.seed,
                )
                if is_main_process():
                    logger.info(
                        "Metric eval: %d samples, top_k=%d, threshold=%.2f, smoothing=%d",
                        len(valid_ds), eval_top_k, eval_threshold, eval_smoothing,
                    )

    eval_runtime_cfg = {
        "top_k": eval_top_k,
        "threshold": eval_threshold,
        "smoothing": eval_smoothing,
        "max_samples": eval_max_samples,
        "batch_size": eval_batch_size,
    }
    af_decode_kwargs = _af_decode_kwargs_from_cfg(cfg)

    eval_collate = cached_ds_mod.cached_eval_collate if use_cache else _shared.collate_valid_batch

    def _eval_loader_factory(subset):
        return DataLoader(
            subset, batch_size=eval_batch_size, shuffle=False,
            num_workers=eval_num_workers,
            collate_fn=eval_collate,
            pin_memory=True,
        )

    def run_metric_eval(ckpt_path: str, ckpt_name: str) -> None:
        if valid_ds is None:
            return
        run_metric_eval_distributed_af(
            model=model_dist, raw_model=raw_model, valid_ds=valid_ds,
            eval_loader_factory=_eval_loader_factory,
            ckpt_path=ckpt_path, ckpt_name=ckpt_name,
            eval_cfg=eval_runtime_cfg, eval_dir=eval_dir, device=device,
            rank=rank, world_size=world_size, distributed=distributed,
            use_af=use_af, af_decode_kwargs=af_decode_kwargs,
            sw_window_sizes=sw_window_sizes, use_cache=use_cache,
        )

    # ---- Train loop ----
    save_every_steps = cfg.train.get("save_every_steps", 0)
    aux_iou_weight = float(cfg.get("aux_iou_weight", 0.0))
    # If the resume ckpt is an end-of-epoch checkpoint (resume_step == 0),
    # epoch resume_epoch is fully trained; advance to the next epoch to avoid
    # re-running it. Mid-epoch ckpts (resume_step > 0) stay on resume_epoch.
    if resume_epoch > 0 and resume_step == 0:
        start_epoch = resume_epoch + 1
    else:
        start_epoch = max(resume_epoch, 1)

    for epoch in range(start_epoch, cfg.train.num_epoch + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        epoch_start_step = resume_step if epoch == resume_epoch else 0

        t0 = time.time()
        (
            train_loss, train_bce, train_iou,
            train_start, train_end, train_length,
        ) = train_one_epoch_with_metric_eval_af(
            model_dist, raw_model, train_loader, optimizer, epoch, cfg, device,
            output_dir, save_every_steps,
            eval_fn=run_metric_eval if me_enabled else None,
            start_step=epoch_start_step,
            aux_iou_weight=aux_iou_weight,
            use_cache=use_cache,
        )
        if is_main_process():
            log_msg = (
                f"Epoch {epoch}  loss={train_loss:.4f}  bce={train_bce:.4f}  "
                f"iou={train_iou:.4f}  start={train_start:.4f}  "
                f"end={train_end:.4f}  len={train_length:.4f}  "
                f"{time.time() - t0:.1f}s"
            )
            logger.info(log_msg)
            ckpt_name = f"ckpt_epoch_{epoch}"
            ckpt_path = output_dir / f"{ckpt_name}.pth"
            torch.save({"epoch": epoch,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict()}, ckpt_path)

        if dist.is_initialized():
            dist.barrier()

        if me_enabled:
            ckpt_path = output_dir / f"ckpt_epoch_{epoch}.pth"
            ckpt_name = f"ckpt_epoch_{epoch}"
            model_dist.eval()
            raw_model.eval()
            run_metric_eval(str(ckpt_path), ckpt_name)
            model_dist.train()
            if not use_cache:
                raw_model.protein_model.eval()
                raw_model.text_encoder.eval()

        if dist.is_initialized():
            dist.barrier()

    if is_main_process():
        torch.save({"epoch": cfg.train.num_epoch, "model": raw_model.state_dict()},
                   output_dir / "final_model.pth")
        logger.info("Done.")

    if distributed:
        dist.destroy_process_group()


# Install our builder as ``_shared.build_model_raw`` for any code that still
# inspects it for sanity (the main() above does not consult it, but other
# downstream tooling may).
_shared.build_model_raw = build_model_attn_af


if __name__ == "__main__":
    main_attn_af()
