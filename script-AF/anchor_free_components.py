"""Anchor-free span grounding components for TexPat-AF.

This module bundles the supplementary layers that ``run_residue_classify_attn_af``
adds on top of the ProtST FiLM+Attention+Conv backbone:

* :class:`AdaLNZeroFusion` — modern text-conditioned residual modulation. The
  scaling factor ``alpha`` is zero-initialised so the layer is the identity at
  construction time; it never disturbs the pre-trained backbone before training
  has a chance to grow ``alpha`` toward useful values.

* :class:`AnchorFreeAuxHead` — three parallel per-residue heads that predict
  span ``start`` / ``end`` / log-``length``. The fourth canonical anchor-free
  output (``in_span``) is intentionally *not* duplicated here; the ProtST
  backbone's existing classifier supplies ``in_span_logit`` so the strong
  residue-level supervision remains untouched.

* :func:`compute_af_composite_loss` — combines ProtST's existing BCE + soft-IoU
  losses with three additional anchor-free losses (focal BCE on start / end
  with soft-Gaussian targets, L1 on length only at ground-truth start
  positions).

* :func:`decode_spans_anchor_free` — converts the three head outputs into
  ``(start, end, score)`` tuples per sample, with fallback to top-k start
  positions when no candidate clears the threshold (early-training coverage)
  and explicit ``length_log`` clamping to prevent runaway exponentials.

* :func:`summarize_anchor_free` and :func:`summarize_sliding_window` — produce
  the metric dictionaries surfaced during training/evaluation.

The flat ``[N_total]`` layout follows the existing ProtST/TorchDrug pipeline:
all per-residue tensors live in a packed 1-D view and are split per sample
via the ``num_residues`` integer tensor. Boundary positions are recovered
from ``region_mask_flat`` (the binary GT residue mask produced by
``collate_residue_batch``) rather than threading new fields through the
collator — that way no ProtST data-loading code has to change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

# ============================================================================
# AdaLN-zero
# ============================================================================


class AdaLNZeroFusion(nn.Module):
    """Residual text-conditioned LayerNorm fusion with zero-init alpha gate.

    Operates on padded residue features of shape ``[B, L_max, D]`` together
    with a pooled text vector ``[B, D_t]``. With ``alpha`` initialised to zero
    the forward computes ``residue`` exactly, which preserves the upstream
    representation at construction time. During training ``alpha`` learns a
    per-text scale for the non-linear refinement branch.
    """

    def __init__(
        self,
        residue_dim: int,
        text_dim: int,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.residue_dim = int(residue_dim)
        self.text_dim = int(text_dim)
        # ``hidden_dim`` is retained for API backward compatibility but unused:
        # the previous implementation included an internal 2-layer MLP block,
        # which roughly tripled FLOPs vs FiLM. The MLP has been removed to match
        # DiT's canonical AdaLN-zero (scale + shift + gate), reducing per-step
        # cost to FiLM-equivalent. Downstream layers (conv tower, etc.) supply
        # the non-linear transformation that the inner MLP previously provided.
        self.hidden_dim = (
            int(hidden_dim) if hidden_dim is not None else self.residue_dim
        )

        self.norm = nn.LayerNorm(self.residue_dim)
        self.gamma = nn.Linear(self.text_dim, self.residue_dim)
        self.beta = nn.Linear(self.text_dim, self.residue_dim)
        self.alpha = nn.Linear(self.text_dim, self.residue_dim)
        # Note: self.mlp removed (see docstring above).

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise so the layer is the identity at construction.

        ``gamma`` defaults to 1 (identity scale), ``beta`` to 0, and the
        ``alpha`` projection to all-zero — the latter ensures the residual
        contribution starts at exactly zero regardless of input.
        """

        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)
        nn.init.zeros_(self.alpha.weight)
        nn.init.zeros_(self.alpha.bias)

    def forward(
        self,
        residue: torch.Tensor,
        text_pooled: torch.Tensor,
        residue_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine padded residue features with a text-conditioned residual.

        Parameters
        ----------
        residue : torch.Tensor
            Padded residue features of shape ``[B, L_max, D]``.
        text_pooled : torch.Tensor
            Pooled text features of shape ``[B, D_t]``.
        residue_mask : torch.Tensor, optional
            Boolean mask of shape ``[B, L_max]`` (``True`` = real residue).
            If supplied the refined output is masked to zero at padded
            positions so downstream layers stay deterministic.
        """

        normed = self.norm(residue)
        gamma = self.gamma(text_pooled).unsqueeze(1)
        beta = self.beta(text_pooled).unsqueeze(1)
        alpha = self.alpha(text_pooled).unsqueeze(1)
        modulated = gamma * normed + beta              # FiLM-style affine on LN-normalized residue
        fused = residue + alpha * modulated            # zero-init alpha gate -> identity at init
        if residue_mask is not None:
            fused = fused * residue_mask.unsqueeze(-1).to(fused.dtype)
        return fused


# ============================================================================
# Anchor-Free Auxiliary Head
# ============================================================================


class _PerResidueMLPHead(nn.Module):
    """Tiny two-layer MLP applied independently at every residue."""

    def __init__(self, embedding_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Re-apply PyTorch default Kaiming-uniform init explicitly.

        The default ``nn.Linear`` already does this, but invoking it here makes
        the initialisation contract explicit (parallel to ``AdaLNZeroFusion``)
        and provides an audit hook for downstream code.
        """

        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                module.reset_parameters()
            elif isinstance(module, nn.LayerNorm):
                module.reset_parameters()

    def forward(self, h_flat: torch.Tensor) -> torch.Tensor:
        return self.net(h_flat).squeeze(-1)


@dataclass
class AnchorFreeOutput:
    """Flat tensors produced by :class:`AnchorFreeAuxHead`.

    Each field has shape ``[N_total]`` matching the packed residue layout used
    by the ProtST pipeline. ``in_span_logit`` is **not** included here — it is
    supplied by the backbone classifier and joined by the caller during loss
    computation and decoding.
    """

    start_logit: torch.Tensor
    end_logit: torch.Tensor
    length_log: torch.Tensor


class AnchorFreeAuxHead(nn.Module):
    """Three parallel residue-level heads: start / end / length.

    These are *auxiliary* heads added on top of the ProtST classifier; they
    enable span-level structured decoding while the original ``in_span_logit``
    continues to receive the strong residue-level supervision.
    """

    def __init__(self, embedding_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.start_head = _PerResidueMLPHead(self.embedding_dim, self.hidden_dim)
        self.end_head = _PerResidueMLPHead(self.embedding_dim, self.hidden_dim)
        self.length_head = _PerResidueMLPHead(self.embedding_dim, self.hidden_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Re-initialise all three heads to PyTorch defaults.

        Required by the TexPat-AF task skill so the initialisation contract is
        explicit (auditable) and matches the ``AdaLNZeroFusion`` interface.
        """

        self.start_head.reset_parameters()
        self.end_head.reset_parameters()
        self.length_head.reset_parameters()

    def forward(self, h_flat: torch.Tensor) -> AnchorFreeOutput:
        """Return three flat ``[N_total]`` tensors."""

        return AnchorFreeOutput(
            start_logit=self.start_head(h_flat),
            end_logit=self.end_head(h_flat),
            length_log=self.length_head(h_flat),
        )


# ============================================================================
# Boundary helpers
# ============================================================================


def recover_gt_boundaries(
    region_mask_flat: torch.Tensor,
    num_residues: torch.Tensor,
    *,
    warn_on_discontinuous: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover per-sample ``span_start0`` / ``span_end0`` / validity from a flat mask.

    The ProtST collator only exposes the binary residue mask. Since InterPro
    spans are contiguous in this benchmark we recover ``[start, end)`` from
    the first and last positive residue inside each sample's slice.

    If a sample's positive mask is *not* a single contiguous block (rare; would
    indicate a data-loading anomaly), the returned ``span_end0`` will widen to
    enclose all positives, over-counting negatives between fragments. When
    ``warn_on_discontinuous=True`` a one-time warning per affected sample is
    printed so the issue surfaces during training rather than silently biasing
    the boundary supervision.

    Parameters
    ----------
    region_mask_flat : torch.Tensor
        Binary residue mask in flat ``[N_total]`` layout (from
        ``collate_residue_batch``).
    num_residues : torch.Tensor
        Long ``[B]`` per-sample residue counts.
    warn_on_discontinuous : bool, optional
        Print a warning when a sample's positive mask contains more than one
        contiguous run. Default ``True``.

    Returns
    -------
    span_start0 : torch.Tensor
        Long tensor of shape ``[B]``; 0-based start residue index per sample.
    span_end0 : torch.Tensor
        Long tensor of shape ``[B]``; 0-based exclusive end index per sample.
    valid : torch.Tensor
        Bool tensor of shape ``[B]``; ``True`` when the sample has at least one
        positive residue. ``False`` samples have ``span_start0 = span_end0 = 0``
        and should be excluded from boundary losses.
    """

    device = region_mask_flat.device
    batch_size = int(num_residues.shape[0])
    starts = torch.zeros(batch_size, dtype=torch.long, device=device)
    ends = torch.zeros(batch_size, dtype=torch.long, device=device)
    valid = torch.zeros(batch_size, dtype=torch.bool, device=device)

    offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(num_residues.to(torch.long), dim=0)

    for index in range(batch_size):
        offset_start = int(offsets[index].item())
        offset_end = int(offsets[index + 1].item())
        if offset_end <= offset_start:
            continue
        sample_mask = region_mask_flat[offset_start:offset_end] > 0.5
        positives = torch.nonzero(sample_mask, as_tuple=False).flatten()
        if positives.numel() == 0:
            continue
        starts[index] = positives[0].to(torch.long)
        ends[index] = (positives[-1] + 1).to(torch.long)
        valid[index] = True
        if warn_on_discontinuous and positives.numel() >= 2:
            # A single contiguous span has positives[-1] - positives[0] + 1 ==
            # positives.numel(); anything larger indicates gaps inside the run.
            span_width = int((positives[-1] - positives[0] + 1).item())
            if span_width != int(positives.numel()):
                print(
                    f"WARN recover_gt_boundaries: sample index={index} has "
                    f"discontinuous positive mask "
                    f"(positives={int(positives.numel())}, span_width={span_width}); "
                    f"using widened [start, end) which may bias boundary supervision."
                )

    return starts, ends, valid


def soft_gaussian_position_flat(
    positions: torch.Tensor,
    sample_valid: torch.Tensor,
    num_residues: torch.Tensor,
    sigma: float,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct a flat ``[N_total]`` Gaussian-blurred boundary target.

    For each sample with ``sample_valid[i] == True`` the target peaks at
    ``positions[i]`` (a local-residue index) and decays with ``exp(-d^2 / 2σ^2)``.
    Invalid samples contribute all zeros.

    Parameters
    ----------
    positions : torch.Tensor
        Long tensor ``[B]`` of per-sample target positions (e.g. ``span_start0``).
    sample_valid : torch.Tensor
        Bool tensor ``[B]`` indicating which samples carry a real boundary.
    num_residues : torch.Tensor
        Long tensor ``[B]`` of per-sample residue counts.
    sigma : float
        Gaussian standard deviation in residue units.
    dtype : torch.dtype, optional
        Floating-point dtype of the returned target tensor.
    """

    device = positions.device
    sigma_value = float(max(sigma, 1e-6))
    chunks: list[torch.Tensor] = []
    for index in range(int(num_residues.shape[0])):
        length = int(num_residues[index].item())
        if length <= 0:
            chunks.append(torch.zeros(0, dtype=dtype, device=device))
            continue
        if not bool(sample_valid[index].item()):
            chunks.append(torch.zeros(length, dtype=dtype, device=device))
            continue
        position = float(positions[index].item())
        grid = torch.arange(length, dtype=dtype, device=device)
        diff = grid - position
        chunks.append(torch.exp(-(diff * diff) / (2.0 * sigma_value * sigma_value)))
    return torch.cat(chunks, dim=0)


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float = 2.0,
    alpha: float = 0.25,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal binary cross-entropy on (possibly soft) targets, masked-mean reduction."""

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probabilities = torch.sigmoid(logits)
    p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
    focal_factor = (1.0 - p_t).clamp_min(0.0).pow(gamma)
    alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = focal_factor * alpha_factor * bce
    if mask is None:
        return loss.mean()
    mask_f = mask.to(loss.dtype)
    loss = loss * mask_f
    denom = mask_f.sum().clamp_min(1.0)
    return loss.sum() / denom


def length_l1_at_starts(
    length_log_flat: torch.Tensor,
    span_start0: torch.Tensor,
    span_end0: torch.Tensor,
    sample_valid: torch.Tensor,
    num_residues: torch.Tensor,
) -> torch.Tensor:
    """L1 loss between predicted log-length at GT start positions and ``log(span_len)``.

    Only samples where ``sample_valid[i] == True`` contribute. The target is
    ``log(max(span_end0 - span_start0, 1))``, clamped to keep ``log`` finite.
    """

    if not bool(sample_valid.any().item()):
        return length_log_flat.sum() * 0.0

    device = length_log_flat.device
    offsets = torch.zeros(int(num_residues.shape[0]) + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(num_residues.to(torch.long), dim=0)

    pred_logs: list[torch.Tensor] = []
    target_logs: list[torch.Tensor] = []
    for index in range(int(num_residues.shape[0])):
        if not bool(sample_valid[index].item()):
            continue
        length = int(num_residues[index].item())
        if length <= 0:
            continue
        start_local = int(span_start0[index].item())
        if start_local < 0 or start_local >= length:
            continue
        flat_idx = int(offsets[index].item()) + start_local
        pred_logs.append(length_log_flat[flat_idx : flat_idx + 1])
        span_len = int(span_end0[index].item()) - start_local
        if span_len < 1:
            span_len = 1
        target_logs.append(
            torch.tensor([math.log(float(span_len))], dtype=length_log_flat.dtype, device=device)
        )

    if not pred_logs:
        return length_log_flat.sum() * 0.0

    pred_tensor = torch.cat(pred_logs, dim=0)
    target_tensor = torch.cat(target_logs, dim=0)
    return F.l1_loss(pred_tensor, target_tensor)


# ============================================================================
# Composite loss
# ============================================================================


@dataclass
class AFLossOutput:
    """Container for the composite TexPat-AF loss components."""

    total: torch.Tensor
    in_span_bce: torch.Tensor
    soft_iou: torch.Tensor
    start_focal: torch.Tensor
    end_focal: torch.Tensor
    length_l1: torch.Tensor


def compute_af_composite_loss(
    *,
    in_span_logit: torch.Tensor,
    region_mask_flat: torch.Tensor,
    num_residues: torch.Tensor,
    anchor_free_output: AnchorFreeOutput | None,
    masked_bce_fn,
    soft_iou_fn,
    aux_iou_weight: float = 0.5,
    start_weight: float = 0.5,
    end_weight: float = 0.5,
    length_weight: float = 0.1,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
    boundary_sigma: float = 2.0,
) -> AFLossOutput:
    """Combine ProtST's residue BCE/soft-IoU with the anchor-free aux losses.

    When ``anchor_free_output`` is ``None`` (pure baseline mode) the returned
    loss is exactly the ProtST attention loss
    ``bce + aux_iou_weight * soft_iou`` — no extra terms are introduced so
    backward compatibility is preserved bit-for-bit.

    Parameters
    ----------
    in_span_logit : torch.Tensor
        Flat ``[N_total]`` logits from the ProtST classifier.
    region_mask_flat : torch.Tensor
        Flat ``[N_total]`` binary target produced by ``collate_residue_batch``.
    num_residues : torch.Tensor
        Long ``[B]`` per-sample residue counts.
    anchor_free_output : AnchorFreeOutput, optional
        Output of :class:`AnchorFreeAuxHead`. When ``None`` the anchor-free
        terms are skipped entirely.
    masked_bce_fn : callable
        ProtST's ``masked_bce_with_auto_pos_weight(logit, target)``.
    soft_iou_fn : callable
        ProtST's ``soft_iou_loss(logit, target, num_residues)``.
    aux_iou_weight, start_weight, end_weight, length_weight : float
        Loss-component weights. The defaults match the TexPat-AF v4 task skill.
    focal_gamma, focal_alpha, boundary_sigma : float
        Focal-loss hyper-parameters and Gaussian width.
    """

    bce = masked_bce_fn(in_span_logit, region_mask_flat)
    iou = (
        soft_iou_fn(in_span_logit, region_mask_flat, num_residues)
        if aux_iou_weight > 0
        else in_span_logit.sum() * 0.0
    )
    total = bce + aux_iou_weight * iou

    if anchor_free_output is None:
        zero = in_span_logit.sum() * 0.0
        return AFLossOutput(
            total=total,
            in_span_bce=bce.detach(),
            soft_iou=iou.detach(),
            start_focal=zero.detach(),
            end_focal=zero.detach(),
            length_l1=zero.detach(),
        )

    span_start0, span_end0, sample_valid = recover_gt_boundaries(
        region_mask_flat, num_residues
    )
    end_inclusive = (span_end0 - 1).clamp(min=0)

    start_target = soft_gaussian_position_flat(
        span_start0,
        sample_valid,
        num_residues,
        boundary_sigma,
        dtype=in_span_logit.dtype,
    )
    end_target = soft_gaussian_position_flat(
        end_inclusive,
        sample_valid,
        num_residues,
        boundary_sigma,
        dtype=in_span_logit.dtype,
    )

    # Mask out residues from samples without valid spans so they do not
    # contribute zero-target / arbitrary-logit penalty.
    sample_mask_flat = torch.repeat_interleave(
        sample_valid.to(in_span_logit.dtype), num_residues.to(torch.long)
    )

    start_focal = focal_bce_with_logits(
        anchor_free_output.start_logit,
        start_target,
        gamma=focal_gamma,
        alpha=focal_alpha,
        mask=sample_mask_flat,
    )
    end_focal = focal_bce_with_logits(
        anchor_free_output.end_logit,
        end_target,
        gamma=focal_gamma,
        alpha=focal_alpha,
        mask=sample_mask_flat,
    )
    length_l1 = length_l1_at_starts(
        anchor_free_output.length_log,
        span_start0,
        span_end0,
        sample_valid,
        num_residues,
    )

    total = total + start_weight * start_focal + end_weight * end_focal + length_weight * length_l1
    return AFLossOutput(
        total=total,
        in_span_bce=bce.detach(),
        soft_iou=iou.detach(),
        start_focal=start_focal.detach(),
        end_focal=end_focal.detach(),
        length_l1=length_l1.detach(),
    )


# ============================================================================
# Decoding
# ============================================================================


@dataclass
class DecodedSpan:
    """A single decoded ``(start, end)`` span with diagnostic provenance.

    ``method`` is one of ``"length"``, ``"end_pair"``, ``"fallback"``. The
    field is typed as ``str`` rather than ``Literal`` so that the dataclass
    can be loaded under ``importlib.util.spec_from_file_location`` (which
    bypasses Python 3.9's class-module registration that ``Literal``
    resolution needs).
    """

    start: int
    end: int
    score: float
    start_score: float
    end_score: float
    span_mean: float
    method: str
    used_fallback: bool


def _topk_above_threshold(
    probs: torch.Tensor,
    threshold: float,
    max_positions: int,
) -> tuple[list[int], list[float], bool]:
    """Return ``(positions, scores, used_fallback)`` from a 1-D probability tensor."""

    if probs.numel() == 0 or max_positions <= 0:
        return [], [], False
    above = probs >= threshold
    used_fallback = False
    if bool(above.any().item()):
        idx = torch.nonzero(above, as_tuple=False).flatten()
        scored = probs[idx]
    else:
        used_fallback = True
        idx = torch.arange(probs.shape[0], device=probs.device)
        scored = probs
    k = int(min(max_positions, idx.shape[0]))
    if k <= 0:
        return [], [], used_fallback
    topk = torch.topk(scored, k=k, largest=True, sorted=True)
    positions = idx[topk.indices].tolist()
    scores = topk.values.tolist()
    return positions, scores, used_fallback


def _span_iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    """IoU between two ``[start, end)`` spans."""

    inter_start = max(a[0], b[0])
    inter_end = min(a[1], b[1])
    intersection = max(0, inter_end - inter_start)
    union = max(0, a[1] - a[0]) + max(0, b[1] - b[0]) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def _build_length_candidates(
    start_positions: list[int],
    start_scores: list[float],
    length_log: torch.Tensor,
    in_span_probs: torch.Tensor,
    valid_length: int,
    *,
    min_span_length: int,
    max_span_length: int,
) -> list[DecodedSpan]:
    """Produce ``length``-mode candidates with explicit ``length_log`` clamping."""

    candidates: list[DecodedSpan] = []
    log_min = math.log(max(min_span_length, 1))
    log_max = math.log(max(max_span_length, 1))
    for start, start_score in zip(start_positions, start_scores):
        if start < 0 or start >= valid_length:
            continue
        log_value = float(length_log[start].item())
        log_value = max(min(log_value, log_max), log_min)
        length = int(round(math.exp(log_value)))
        length = max(min_span_length, min(length, max_span_length))
        end = min(start + length, valid_length)
        if end - start < min_span_length:
            continue
        span_mean = float(in_span_probs[start:end].mean().item())
        score = float(start_score) * span_mean
        candidates.append(
            DecodedSpan(
                start=int(start),
                end=int(end),
                score=score,
                start_score=float(start_score),
                end_score=0.0,
                span_mean=span_mean,
                method="length",
                used_fallback=False,
            )
        )
    return candidates


def _build_end_pair_candidates(
    start_positions: list[int],
    start_scores: list[float],
    end_logit: torch.Tensor,
    in_span_probs: torch.Tensor,
    valid_length: int,
    *,
    end_threshold: float,
    max_end_positions_per_start: int,
    min_span_length: int,
    max_span_length: int,
) -> list[DecodedSpan]:
    """Produce ``end_pair``-mode candidates by ranking each start's end candidates."""

    candidates: list[DecodedSpan] = []
    end_probs = torch.sigmoid(end_logit)
    for start, start_score in zip(start_positions, start_scores):
        window_lo = start + min_span_length - 1
        window_hi = min(start + max_span_length, valid_length)
        if window_hi <= window_lo:
            continue
        sub_probs = end_probs[window_lo:window_hi]
        if sub_probs.numel() == 0:
            continue
        local_idx, local_scores, _ = _topk_above_threshold(
            sub_probs, end_threshold, max_end_positions_per_start
        )
        for end_idx_local, end_score in zip(local_idx, local_scores):
            end_inclusive = window_lo + int(end_idx_local)
            end_exclusive = end_inclusive + 1
            if end_exclusive - start < min_span_length:
                continue
            if end_exclusive > valid_length:
                continue
            span_mean = float(in_span_probs[start:end_exclusive].mean().item())
            score = float(start_score) * float(end_score) * span_mean
            candidates.append(
                DecodedSpan(
                    start=int(start),
                    end=int(end_exclusive),
                    score=score,
                    start_score=float(start_score),
                    end_score=float(end_score),
                    span_mean=span_mean,
                    method="end_pair",
                    used_fallback=False,
                )
            )
    return candidates


def _nms(
    candidates: list[DecodedSpan],
    iou_threshold: float,
    top_k: int,
) -> list[DecodedSpan]:
    """Greedy non-maximum suppression by span IoU."""

    ordered = sorted(candidates, key=lambda span: span.score, reverse=True)
    kept: list[DecodedSpan] = []
    for proposal in ordered:
        if len(kept) >= top_k:
            break
        suppressed = False
        for selected in kept:
            if _span_iou((proposal.start, proposal.end), (selected.start, selected.end)) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(proposal)
    return kept


def decode_spans_anchor_free(
    *,
    in_span_logit_flat: torch.Tensor,
    af_output: AnchorFreeOutput,
    num_residues: torch.Tensor,
    length_method: str = "both",
    start_threshold: float = 0.3,
    end_threshold: float = 0.3,
    max_start_positions: int = 32,
    max_end_positions_per_start: int = 8,
    max_candidates_before_nms: int = 256,
    top_k: int = 10,
    nms_iou_threshold: float = 0.5,
    min_span_length: int = 5,
    max_span_length: int = 500,
) -> tuple[list[list[DecodedSpan]], list[bool]]:
    """Decode top-K span proposals per sample from the four head outputs.

    ``in_span_logit_flat`` is the **backbone classifier output** (not from the
    anchor-free head); it is sliced per sample via ``num_residues`` and used to
    compute the in-span-mean score component of each candidate.

    Each sample's decoding obeys a hard candidate cap, so the total compute is
    ``O(max_start_positions * max_end_positions_per_start)`` regardless of
    sequence length — there is no ``O(L^2)`` path.

    When the start head leaves no position above ``start_threshold`` the
    decoder falls back to the top-``max_start_positions`` start indices ranked
    by raw sigmoid; this guarantees ``af_decode_coverage`` ≈ 1.0 throughout
    training. The per-sample ``used_fallback`` flag in the returned bool list
    tracks how often this happened.

    Returns
    -------
    decoded : list[list[DecodedSpan]]
        ``decoded[i]`` is the list of surviving spans for sample ``i``.
    used_fallback : list[bool]
        ``used_fallback[i]`` is ``True`` when the sample required the start
        threshold fallback or the empty-decoder secondary fallback. This is
        reported as ``af_decode_coverage = 1 - mean(used_fallback)``.
    """

    if length_method not in {"length", "end_pair", "both"}:
        raise ValueError(f"Unknown length_method: {length_method!r}")

    device = in_span_logit_flat.device
    offsets = torch.zeros(int(num_residues.shape[0]) + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(num_residues.to(torch.long), dim=0)

    in_span_probs_full = torch.sigmoid(in_span_logit_flat)

    decoded: list[list[DecodedSpan]] = []
    used_fallback: list[bool] = []

    for index in range(int(num_residues.shape[0])):
        valid_length = int(num_residues[index].item())
        if valid_length < min_span_length:
            decoded.append([])
            used_fallback.append(True)
            continue
        offset_start = int(offsets[index].item())
        offset_end = int(offsets[index + 1].item())
        in_span_probs = in_span_probs_full[offset_start:offset_end]
        start_logit = af_output.start_logit[offset_start:offset_end]
        end_logit = af_output.end_logit[offset_start:offset_end]
        length_log = af_output.length_log[offset_start:offset_end]

        start_probs = torch.sigmoid(start_logit)
        start_positions, start_scores, fallback_used = _topk_above_threshold(
            start_probs, start_threshold, max_start_positions
        )

        candidates: list[DecodedSpan] = []
        if length_method in ("length", "both"):
            candidates.extend(
                _build_length_candidates(
                    start_positions,
                    start_scores,
                    length_log,
                    in_span_probs,
                    valid_length,
                    min_span_length=min_span_length,
                    max_span_length=max_span_length,
                )
            )
        if length_method in ("end_pair", "both"):
            candidates.extend(
                _build_end_pair_candidates(
                    start_positions,
                    start_scores,
                    end_logit,
                    in_span_probs,
                    valid_length,
                    end_threshold=end_threshold,
                    max_end_positions_per_start=max_end_positions_per_start,
                    min_span_length=min_span_length,
                    max_span_length=max_span_length,
                )
            )

        sample_fallback = fallback_used

        if not candidates:
            # Secondary fallback: produce at least one span centered at the
            # highest-probability start with minimum span length so coverage
            # stays 1.0 and boundary_mae is computed on every sample.
            sample_fallback = True
            best_idx = int(start_probs.argmax().item()) if start_probs.numel() > 0 else 0
            best_idx = min(best_idx, max(0, valid_length - min_span_length))
            end = min(best_idx + min_span_length, valid_length)
            if end > best_idx:
                span_mean = float(in_span_probs[best_idx:end].mean().item())
                candidates.append(
                    DecodedSpan(
                        start=int(best_idx),
                        end=int(end),
                        score=span_mean,
                        start_score=float(start_probs[best_idx].item()) if start_probs.numel() > 0 else 0.0,
                        end_score=0.0,
                        span_mean=span_mean,
                        method="fallback",
                        used_fallback=True,
                    )
                )

        if len(candidates) > max_candidates_before_nms:
            candidates = sorted(candidates, key=lambda span: span.score, reverse=True)[
                :max_candidates_before_nms
            ]

        surviving = _nms(candidates, iou_threshold=nms_iou_threshold, top_k=top_k)
        decoded.append(surviving)
        used_fallback.append(bool(sample_fallback))

    return decoded, used_fallback


# ============================================================================
# Sample-level predictions and summaries
# ============================================================================


@dataclass
class AnchorFreeSamplePrediction:
    """Per-sample anchor-free prediction bundle used by metric aggregation."""

    sample_id: str
    kind: str
    site_type: str
    sequence_length: int
    gold_span: tuple[int, int]
    topk_spans: list[tuple[int, int, float]]
    top1_iou: float
    best_iou_at_k: float
    hit_at_k: float
    topk_avg_iou: float
    boundary_mae: float
    used_fallback: bool


def build_anchor_free_sample_prediction(
    *,
    sample_id: str,
    kind: str,
    site_type: str,
    sequence_length: int,
    gold_span: tuple[int, int],
    decoded_spans: list[DecodedSpan],
    used_fallback: bool,
    top_k: int = 10,
    max_boundary_mae: float | None = None,
) -> AnchorFreeSamplePrediction:
    """Aggregate a sample's decoded spans into the metric record."""

    topk: list[tuple[int, int, float]] = []
    for proposal in decoded_spans[:top_k]:
        topk.append((int(proposal.start), int(proposal.end), float(proposal.score)))

    if topk:
        ious = [_span_iou(gold_span, (start, end)) for start, end, _ in topk]
        top1_iou = ious[0]
        best_iou = max(ious)
        hit_at_k = float(any(max(0, min(gold_span[1], end) - max(gold_span[0], start)) > 0
                             for start, end, _ in topk))
        # ⚠ Divide by ``top_k`` (not ``len(ious)``) so models that decode fewer
        # candidates do not get artificially inflated topk_avg_iou. Missing
        # slots count as IoU=0 — same convention as sliding-window evaluation
        # where windows that don't exist contribute zero.
        topk_avg_iou = sum(ious) / max(top_k, 1)
        first_start, first_end, _ = topk[0]
        boundary_mae = (abs(first_start - gold_span[0]) + abs(first_end - gold_span[1])) / 2.0
    else:
        top1_iou = 0.0
        best_iou = 0.0
        hit_at_k = 0.0
        topk_avg_iou = 0.0
        sentinel = (
            max(sequence_length, gold_span[1] - gold_span[0])
            if max_boundary_mae is None
            else float(max_boundary_mae)
        )
        boundary_mae = float(sentinel)

    return AnchorFreeSamplePrediction(
        sample_id=str(sample_id),
        kind=str(kind),
        site_type=str(site_type),
        sequence_length=int(sequence_length),
        gold_span=gold_span,
        topk_spans=topk,
        top1_iou=float(top1_iou),
        best_iou_at_k=float(best_iou),
        hit_at_k=float(hit_at_k),
        topk_avg_iou=float(topk_avg_iou),
        boundary_mae=float(boundary_mae),
        used_fallback=bool(used_fallback),
    )


def _kind_filter(
    items: list[AnchorFreeSamplePrediction], kind: str
) -> list[AnchorFreeSamplePrediction]:
    return [item for item in items if item.kind == kind]


def summarize_anchor_free(
    predictions: list[AnchorFreeSamplePrediction],
) -> dict[str, float]:
    """Aggregate per-sample anchor-free predictions into the locked metric schema.

    Returns exactly eight ``af_*`` keys:

    ``af_patch_iou``           — top-1 decoded-span IoU averaged over samples
                                  (NOT residue-threshold patch IoU; the name
                                  is reused only for ``main_metric`` parity).
    ``af_best_iou_in_top10``   — best of top-K spans IoU averaged.
    ``af_hit_at_10``           — fraction of samples with non-zero overlap.
    ``af_top10_avg_iou``       — mean of top-K span IoUs averaged.
    ``af_domain_patch_iou``    — ``af_patch_iou`` restricted to ``kind=='domain'``.
    ``af_site_patch_iou``      — ``af_patch_iou`` restricted to ``kind=='site'``.
    ``af_boundary_mae``        — mean of per-sample ``boundary_mae`` (top-1).
    ``af_nonfallback_rate``    — fraction of samples whose decoded span did
                                  *not* require either fallback path
                                  (``= 1 - mean(used_fallback)``). The second-
                                  level fallback already guarantees an output
                                  span for every sample (so true "decode
                                  coverage" is always ≈ 1.0); this key tracks
                                  decoder confidence rather than reachability.
    """

    if not predictions:
        return {
            "af_patch_iou": 0.0,
            "af_best_iou_in_top10": 0.0,
            "af_hit_at_10": 0.0,
            "af_top10_avg_iou": 0.0,
            "af_domain_patch_iou": 0.0,
            "af_site_patch_iou": 0.0,
            "af_boundary_mae": 0.0,
            "af_nonfallback_rate": 0.0,
        }

    count = len(predictions)
    af_patch_iou = sum(item.top1_iou for item in predictions) / count
    af_best = sum(item.best_iou_at_k for item in predictions) / count
    af_hit = sum(item.hit_at_k for item in predictions) / count
    af_top10_avg = sum(item.topk_avg_iou for item in predictions) / count
    domain_items = _kind_filter(predictions, "domain")
    site_items = _kind_filter(predictions, "site")
    af_domain = (
        sum(item.top1_iou for item in domain_items) / len(domain_items)
        if domain_items
        else 0.0
    )
    af_site = (
        sum(item.top1_iou for item in site_items) / len(site_items) if site_items else 0.0
    )
    af_boundary = sum(item.boundary_mae for item in predictions) / count
    af_nonfallback = 1.0 - (sum(1.0 for item in predictions if item.used_fallback) / count)
    return {
        "af_patch_iou": float(af_patch_iou),
        "af_best_iou_in_top10": float(af_best),
        "af_hit_at_10": float(af_hit),
        "af_top10_avg_iou": float(af_top10_avg),
        "af_domain_patch_iou": float(af_domain),
        "af_site_patch_iou": float(af_site),
        "af_boundary_mae": float(af_boundary),
        "af_nonfallback_rate": float(af_nonfallback),
    }


# ============================================================================
# Sliding-window evaluation
# ============================================================================


def _generate_sliding_windows(
    sequence_length: int,
    window_sizes: tuple[int, ...],
    stride_ratio: float,
) -> list[tuple[int, int]]:
    """Deterministic 0-based ``[start, end)`` windows."""

    if sequence_length <= 0:
        return []
    candidates: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw_size in sorted({int(size) for size in window_sizes if int(size) > 0}):
        size = min(raw_size, sequence_length)
        if size < raw_size:
            window = (0, sequence_length)
            if window not in seen:
                candidates.append(window)
                seen.add(window)
            continue
        stride = max(1, int(round(size * stride_ratio)))
        position = 0
        while position + size <= sequence_length:
            window = (position, position + size)
            if window not in seen:
                candidates.append(window)
                seen.add(window)
            position += stride
        tail = (sequence_length - size, sequence_length)
        if tail not in seen and tail[0] >= 0:
            candidates.append(tail)
            seen.add(tail)
    return candidates


def summarize_sliding_window(
    *,
    in_span_probs_per_sample,
    gold_spans,
    sequence_lengths,
    kinds,
    window_sizes=(15, 31, 63, 127, 255),
    stride_ratio: float = 0.5,
    top_k: int = 10,
) -> dict:
    """Aggregate sliding-window-decoded metrics using the same backbone in-span probs.

    Returns the locked eight ``sw_*`` keys mirroring the AF schema for
    apples-to-apples comparison on the same checkpoint.

    ⚠ ``window_sizes`` default is a generic ladder. **For paper Table 1
    comparisons against prior sliding-window baselines** (e.g. the values in
    the project's existing baseline table), the caller MUST override
    ``window_sizes`` via config to match the historical baseline windowing
    exactly — otherwise ``sw_*`` vs prior numbers is not apples-to-apples.
    The default here is only a placeholder for internal development sanity
    checks and ablation runs that compare AF vs SW *on the same checkpoint*
    (where the windowing choice is consistent within the comparison).
    """

    if not (
        len(in_span_probs_per_sample)
        == len(gold_spans)
        == len(sequence_lengths)
        == len(kinds)
    ):
        raise ValueError("summarize_sliding_window inputs must have identical lengths.")

    top1: list[float] = []
    best: list[float] = []
    hit: list[float] = []
    top10_avg: list[float] = []
    kinds_used: list[str] = []

    for index, probs in enumerate(in_span_probs_per_sample):
        seq_len = int(sequence_lengths[index])
        candidates = _generate_sliding_windows(seq_len, window_sizes, stride_ratio)
        scored: list[tuple[int, int, float]] = []
        for start, end in candidates:
            if end <= start or end > probs.shape[0]:
                continue
            window = probs[start:end]
            if window.numel() == 0:
                continue
            scored.append((start, end, float(window.mean().item())))
        if not scored:
            top1.append(0.0)
            best.append(0.0)
            hit.append(0.0)
            top10_avg.append(0.0)
            kinds_used.append(kinds[index])
            continue
        scored.sort(key=lambda item: item[2], reverse=True)
        topk = scored[:top_k]
        ious = [_span_iou(gold_spans[index], (start, end)) for start, end, _ in topk]
        overlaps = [
            max(0, min(gold_spans[index][1], end) - max(gold_spans[index][0], start)) > 0
            for start, end, _ in topk
        ]
        top1.append(float(ious[0]))
        best.append(float(max(ious)))
        hit.append(float(any(overlaps)))
        # Divide by ``top_k`` (not ``len(ious)``) so this metric is directly
        # comparable to ``af_top10_avg_iou`` (which also fixes its denominator
        # at top_k). For short sequences with fewer candidate windows the
        # two would otherwise diverge.
        top10_avg.append(float(sum(ious) / float(top_k)))
        kinds_used.append(kinds[index])

    if not top1:
        return {
            "sw_top1_iou_mean": 0.0,
            "sw_best_iou_in_top10_mean": 0.0,
            "sw_hit_at_10": 0.0,
            "sw_domain_best_iou_in_top10": 0.0,
            "sw_site_best_iou_in_top10": 0.0,
            "sw_best_iou_top10_ge_0_5": 0.0,
            "sw_best_iou_top10_ge_0_7": 0.0,
            "sw_top10_avg_iou": 0.0,
        }

    count = len(top1)
    sw_top1 = sum(top1) / count
    sw_best = sum(best) / count
    sw_hit = sum(hit) / count
    sw_top10_avg = sum(top10_avg) / count
    domain_best = [
        value for value, kind in zip(best, kinds_used) if kind == "domain"
    ]
    site_best = [value for value, kind in zip(best, kinds_used) if kind == "site"]
    sw_domain = sum(domain_best) / len(domain_best) if domain_best else 0.0
    sw_site = sum(site_best) / len(site_best) if site_best else 0.0
    sw_ge_05 = sum(1.0 for value in best if value >= 0.5) / count
    sw_ge_07 = sum(1.0 for value in best if value >= 0.7) / count
    return {
        "sw_top1_iou_mean": float(sw_top1),
        "sw_best_iou_in_top10_mean": float(sw_best),
        "sw_hit_at_10": float(sw_hit),
        "sw_domain_best_iou_in_top10": float(sw_domain),
        "sw_site_best_iou_in_top10": float(sw_site),
        "sw_best_iou_top10_ge_0_5": float(sw_ge_05),
        "sw_best_iou_top10_ge_0_7": float(sw_ge_07),
        "sw_top10_avg_iou": float(sw_top10_avg),
    }
