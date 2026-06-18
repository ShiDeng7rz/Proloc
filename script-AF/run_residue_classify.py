#!/usr/bin/env python3
"""
Text-conditioned per-residue binary classification for region localization.

Pipeline (replaces the CLIP-style contrastive head in run_region_contrast.py):
  1. Protein encoder  (frozen) -> per-residue features [total_residues, D]
  2. Text encoder     (frozen) -> text feature [B, D]
  3. Interaction head (FiLM / bilinear / concat) modulates residues by text
  4. Classification head (MLP) -> per-residue logit (region or not)
  5. Loss: masked BCE against ground-truth region mask (start:end=1), optional Soft-IoU aux

Eval: reuses the sliding-window framework by scoring each candidate window as
mean(prob) inside it. Output JSON format matches eval_results/*.json so that
summarize_eval.py and eval_test_sliding_window.py compatible pipelines keep working.

Usage (multi-GPU):
    conda run -n lps-protst --no-capture-output \
        torchrun --nproc_per_node=4 script/run_residue_classify.py \
            -c residue_classify_esm2/config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

import yaml
from easydict import EasyDict
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchdrug import core
from protst import data as protst_data
from protst import model as protst_model  # noqa: F401 -- registers PretrainESM

from script.run_region_contrast import (
    TextEncoder,
    RegionContrastDataset,
    load_config,
    set_seed,
    find_resume_checkpoint,
    load_protst_checkpoint,
)
from script.eval_sliding_window import (
    load_valid_data,
    compute_overlap,
    aggregate_metrics,
)

logger = logging.getLogger(__name__)


# ============================= Collate ======================================

def collate_residue_batch(batch: list[dict]):
    """Pack proteins + build flat per-residue GT mask concatenated across the batch."""
    proteins = [item["protein"] for item in batch]
    packed_protein = protst_data.Protein.pack(proteins)
    num_residues = packed_protein.num_residues.tolist()  # per-sample residue counts

    masks = []
    for i, item in enumerate(batch):
        L = num_residues[i]
        m = torch.zeros(L, dtype=torch.float)
        s = max(0, min(int(item["start"]), L))
        e = max(s, min(int(item["end"]), L))
        m[s:e] = 1.0
        masks.append(m)
    region_mask_flat = torch.cat(masks, dim=0)  # [total_residues]

    # Pad text ids
    text_list = [item["text_ids"] for item in batch]
    max_len = max(t.shape[0] for t in text_list)
    padded_texts = torch.zeros(len(text_list), max_len, dtype=torch.long)
    for i, t in enumerate(text_list):
        padded_texts[i, :t.shape[0]] = t

    return {
        "graph": packed_protein,
        "region_mask_flat": region_mask_flat,
        "text_ids": padded_texts,
    }


# ============================= Model ========================================

class FiLMInteraction(nn.Module):
    """Text-conditioned feature-wise linear modulation:  h_i = gamma(t) * r_i + beta(t)."""

    def __init__(self, dim: int):
        super().__init__()
        self.to_gamma = nn.Linear(dim, dim)
        self.to_beta = nn.Linear(dim, dim)
        nn.init.zeros_(self.to_gamma.weight)
        nn.init.ones_(self.to_gamma.bias)     # identity modulation at init
        nn.init.zeros_(self.to_beta.weight)
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, residue_feature: torch.Tensor,
                text_per_residue: torch.Tensor) -> torch.Tensor:
        gamma = self.to_gamma(text_per_residue)
        beta = self.to_beta(text_per_residue)
        return gamma * residue_feature + beta


class ConcatMLPInteraction(nn.Module):
    """Simple baseline: concat residue and text, MLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
        )

    def forward(self, residue_feature, text_per_residue):
        return self.mlp(torch.cat([residue_feature, text_per_residue], dim=-1))


class BilinearInteraction(nn.Module):
    """h_i = (W_r r_i) * (W_t t)   elementwise (projected residue gated by projected text)."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj_r = nn.Linear(dim, dim)
        self.proj_t = nn.Linear(dim, dim)

    def forward(self, residue_feature, text_per_residue):
        return self.proj_r(residue_feature) * self.proj_t(text_per_residue)


def build_interaction(kind: str, dim: int) -> nn.Module:
    kind = kind.lower()
    if kind == "film":
        return FiLMInteraction(dim)
    if kind == "concat_mlp":
        return ConcatMLPInteraction(dim)
    if kind == "bilinear":
        return BilinearInteraction(dim)
    raise ValueError(f"unknown interaction: {kind}")


class ResidueClassifyModel(nn.Module):
    """
    Forward:
        protein_model -> residue_feature [N_total, D] (flat across batch via torchdrug packing)
        text_encoder  -> text_feature    [B, D]
        expand text to [N_total, D] via repeat_interleave(num_residues)
        interaction(residue, text) -> [N_total, D]
        classify -> logit [N_total]
    """

    def __init__(self, protein_model, text_encoder: TextEncoder,
                 proj_dim: int = 512, interaction: str = "film"):
        super().__init__()
        self.protein_model = protein_model
        self.text_encoder = text_encoder
        self.interaction_kind = interaction
        self.interaction = build_interaction(interaction, proj_dim)
        self.classify = nn.Sequential(
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, 1),
        )

    def encode(self, graph, text_ids):
        """Return (residue_feature [N_total, D], text_feature [B, D], num_residues [B])."""
        prot_out = self.protein_model(graph, graph.residue_feature.float())
        residue_feature = prot_out["residue_feature"]       # [N_total, D]
        text_feature = self.text_encoder(text_ids)          # [B, D]
        num_residues = graph.num_residues.to(residue_feature.device)
        # Catch ESM-2's silent truncation (>1022 residues) before it cascades into
        # a FiLM shape mismatch. If this fires, cap max_seq_len in config to 1022.
        if residue_feature.shape[0] != int(num_residues.sum().item()):
            raise RuntimeError(
                f"residue_feature rows ({residue_feature.shape[0]}) != "
                f"sum(num_residues) ({int(num_residues.sum().item())}). "
                f"Likely cause: protein longer than encoder max length was truncated. "
                f"Set data.max_seq_len <= 1022 in config."
            )
        return residue_feature, text_feature, num_residues

    def residue_logits(self, residue_feature, text_feature, num_residues):
        """Compute per-residue logit given encoded features."""
        # Expand text to per-residue: each residue gets its protein's text vector
        text_per_residue = text_feature.repeat_interleave(num_residues, dim=0)
        h = self.interaction(residue_feature, text_per_residue)
        logit = self.classify(h).squeeze(-1)                 # [N_total]
        return logit

    def forward(self, graph, text_ids):
        residue_feature, text_feature, num_residues = self.encode(graph, text_ids)
        logit = self.residue_logits(residue_feature, text_feature, num_residues)
        return logit, num_residues


# ============================= Loss =========================================

def masked_bce_with_auto_pos_weight(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-residue BCE with pos_weight = N_neg / max(N_pos, 1) (clamped).

    logit, target: [N_total] flat tensors (already excludes padding by construction).
    """
    n_pos = target.sum().clamp(min=1.0)
    n_neg = (1.0 - target).sum().clamp(min=1.0)
    pos_weight = (n_neg / n_pos).detach()
    pos_weight = pos_weight.clamp(max=200.0)  # guard against extreme imbalance
    return F.binary_cross_entropy_with_logits(logit, target, pos_weight=pos_weight)


def soft_iou_loss(logit: torch.Tensor, target: torch.Tensor,
                  num_residues: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft-IoU per-sample averaged. Uses sigmoid(logit) as soft pred."""
    prob = torch.sigmoid(logit)
    losses = []
    offsets = torch.cat([torch.zeros(1, dtype=num_residues.dtype, device=num_residues.device),
                         num_residues.cumsum(0)])
    for i in range(num_residues.shape[0]):
        s, e = int(offsets[i].item()), int(offsets[i + 1].item())
        p = prob[s:e]
        t = target[s:e]
        inter = (p * t).sum()
        union = p.sum() + t.sum() - inter
        iou = inter / (union + eps)
        losses.append(1.0 - iou)
    return torch.stack(losses).mean()


# ============================= Build ========================================

def build_model(cfg, device):
    # Protein encoder (ESM-2 via torchdrug registry for this first version)
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)

    # Text encoder (rebuilt architecture, weights loaded from ProtST ckpt)
    text_encoder = TextEncoder(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )

    model = ResidueClassifyModel(
        protein_model,
        text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        interaction=cfg.get("interaction", "film"),
    )

    # Load ProtST checkpoint into encoders (protein + text bert + text_mlp + logit_scale).
    # logit_scale / region_attn do not exist here so they'll be skipped automatically.
    if cfg.get("protst_checkpoint"):
        load_protst_checkpoint(model, os.path.expanduser(cfg.protst_checkpoint))

    # Hard-freeze both encoders (per user requirement)
    for p in model.protein_model.parameters():
        p.requires_grad = False
    for p in model.text_encoder.parameters():
        p.requires_grad = False
    logger.info("Frozen: protein_model, text_encoder (all params)")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("Trainable: %.3fM / %.2fM (%.2f%%)  [interaction=%s]",
                trainable / 1e6, total / 1e6, 100 * trainable / total,
                cfg.get("interaction", "film"))
    return model.to(device)


def build_optimizer(model, cfg):
    lr = float(cfg.optimizer.lr)
    weight_decay = float(cfg.optimizer.get("weight_decay", 0.01))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logger.info("Optimizer: %d trainable tensors, lr=%.1e", len(trainable_params), lr)
    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


# ============================= Sliding-window eval ==========================

@torch.no_grad()
def encode_single_for_eval(model: ResidueClassifyModel, seq: str, text: str, device):
    """Encode a single protein+text pair; returns (prob [L], None) on the device."""
    # Protein
    protein = protst_data.Protein.from_sequence(seq, atom_feature=None, bond_feature=None)
    graph = protst_data.Protein.pack([protein]).to(device)
    # Text
    tok = model.text_encoder.tokenizer.encode(
        text, max_length=128, truncation=True, add_special_tokens=False,
    )
    text_ids = torch.tensor([tok], dtype=torch.long, device=device)
    if text_ids.shape[1] == 0:
        text_ids = torch.zeros((1, 1), dtype=torch.long, device=device)

    residue_feature, text_feature, num_residues = model.encode(graph, text_ids)
    logit = model.residue_logits(residue_feature, text_feature, num_residues)
    prob = torch.sigmoid(logit)
    return prob  # [L]


def score_windows_from_prob(prob: torch.Tensor, window_sizes: list[int],
                            stride: int, stride_ratio: float) -> list[dict]:
    """Each candidate window's score = mean(prob) inside it. Return sorted desc."""
    seq_len = prob.shape[0]
    cumsum = torch.cat([torch.zeros(1, device=prob.device), prob.cumsum(0)])
    results = []
    for win in window_sizes:
        if win > seq_len:
            continue
        step = stride if stride > 0 else max(1, int(win * stride_ratio))
        for start in range(0, seq_len - win + 1, step):
            end = start + win
            score = (cumsum[end] - cumsum[start]).item() / win
            results.append({
                "start": start,
                "end": end,
                "window_size": win,
                "similarity": score,  # keep field name so downstream code is unchanged
            })
    results.sort(key=lambda x: -x["similarity"])
    return results


@torch.no_grad()
def evaluate_sample_residue(model: ResidueClassifyModel, record: dict, device,
                            window_sizes: list[int], stride: int, topk: int,
                            stride_ratio: float = 0.2) -> dict | None:
    """Same return shape as eval_sliding_window.evaluate_sample for format compatibility."""
    seq = record["sequence"]
    seq_len = len(seq)
    gt_start = record["gt_start"]
    gt_end = record["gt_end"]

    prob = encode_single_for_eval(model, seq, record["function_text"], device)
    all_windows = score_windows_from_prob(prob, window_sizes, stride, stride_ratio)
    if not all_windows:
        return None

    topk_windows = all_windows[:topk]
    topk_results = []
    for w in topk_windows:
        overlap = compute_overlap(w["start"], w["end"], gt_start, gt_end)
        topk_results.append({**w, **overlap})

    best_iou = max(r["iou"] for r in topk_results)
    best_recall = max(r["recall"] for r in topk_results)
    best_precision = max(r["precision"] for r in topk_results)
    hit = any(r["intersection"] > 0 for r in topk_results)

    return {
        "protein_id": record.get("protein_id", ""),
        "kind": record.get("kind", ""),
        "interpro_id": record.get("interpro_id", ""),
        "function_text": record["function_text"],
        "seq_len": seq_len,
        "gt_start": gt_start,
        "gt_end": gt_end,
        "gt_len": gt_end - gt_start,
        "num_windows_scored": len(all_windows),
        "top1_start": topk_results[0]["start"],
        "top1_end": topk_results[0]["end"],
        "top1_window_size": topk_results[0]["window_size"],
        "top1_similarity": topk_results[0]["similarity"],
        "top1_iou": topk_results[0]["iou"],
        "top1_recall": topk_results[0]["recall"],
        "top1_precision": topk_results[0]["precision"],
        "best_iou_in_topk": best_iou,
        "best_recall_in_topk": best_recall,
        "best_precision_in_topk": best_precision,
        "hit_at_k": hit,
        "topk_details": topk_results,
    }


# ============================= Training =====================================

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        return local_rank, rank, world_size, True
    return 0, 0, 1, False


def train_one_epoch(model, raw_model, loader, optimizer, epoch, cfg, device,
                    output_dir, save_every_steps, sw_eval_fn=None, start_step=0,
                    aux_iou_weight: float = 0.0):
    model.train()
    # Keep frozen modules in eval mode (disables dropout / BN running stats)
    raw_model.protein_model.eval()
    raw_model.text_encoder.eval()

    total_loss = 0.0
    total_bce = 0.0
    total_iou = 0.0
    total_samples = 0

    from tqdm import tqdm
    pbar = tqdm(loader, desc=f"Epoch {epoch} train", ncols=120,
                disable=not is_main_process())

    for step, batch in enumerate(pbar):
        if step < start_step:
            continue
        optimizer.zero_grad()

        graph = batch["graph"].to(device)
        text_ids = batch["text_ids"].to(device)
        region_mask_flat = batch["region_mask_flat"].to(device)

        logit, num_residues = model(graph=graph, text_ids=text_ids)
        bce = masked_bce_with_auto_pos_weight(logit, region_mask_flat)

        loss = bce
        iou_val = torch.tensor(0.0, device=device)
        if aux_iou_weight > 0:
            iou_val = soft_iou_loss(logit, region_mask_flat, num_residues)
            loss = loss + aux_iou_weight * iou_val

        loss.backward()
        if cfg.get("max_grad_norm", 0) > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
        optimizer.step()

        bs = graph.batch_size
        total_loss += loss.item() * bs
        total_bce += bce.item() * bs
        total_iou += iou_val.item() * bs
        total_samples += bs

        with torch.no_grad():
            pred = (torch.sigmoid(logit) > 0.5).float()
            acc = (pred == region_mask_flat).float().mean().item()
            pos_rate = region_mask_flat.mean().item()

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            bce=f"{bce.item():.4f}",
            iou=f"{iou_val.item():.4f}",
            acc=f"{acc:.3f}",
            p=f"{pos_rate:.2f}",
        )

        if save_every_steps > 0 and (step + 1) % save_every_steps == 0 and is_main_process():
            ckpt_name = f"ckpt_ep{epoch}_step{step + 1}"
            ckpt_path = output_dir / f"{ckpt_name}.pth"
            torch.save({"epoch": epoch, "step": step + 1,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict()}, ckpt_path)
            logger.info("Saved %s  (loss=%.4f  bce=%.4f)", ckpt_name, loss.item(), bce.item())

            if sw_eval_fn is not None:
                model.eval()
                sw_eval_fn(str(ckpt_path), ckpt_name)
                model.train()
                raw_model.protein_model.eval()
                raw_model.text_encoder.eval()

    pbar.close()
    n = max(total_samples, 1)
    return total_loss / n, total_bce / n, total_iou / n


# ============================= Main =========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest validated checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    local_rank, rank, world_size, distributed = setup_distributed()
    set_seed(args.seed + rank)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if not is_main_process():
        logging.getLogger().setLevel(logging.WARNING)

    output_dir = Path(cfg.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process():
        logger.info("Output: %s", output_dir)
        logger.info("Distributed: %s, world_size: %d", distributed, world_size)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # --- Model ---
    model = build_model(cfg, device)
    tokenizer = model.text_encoder.tokenizer
    if is_main_process():
        logger.info("Model: %.1fM params", sum(p.numel() for p in model.parameters()) / 1e6)

    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        raw_model = model.module
    else:
        raw_model = model

    # --- Data ---
    train_ds = RegionContrastDataset(
        cfg.data.train_file, cfg.data.get("max_seq_len", 1024),
        tokenizer, cfg.data.get("max_text_length", 128),
        max_samples=cfg.data.get("max_train_samples", 0),
    )

    if distributed:
        train_sampler = DistributedSampler(train_ds, shuffle=True)
    else:
        train_sampler = None
    train_loader = DataLoader(
        train_ds, batch_size=cfg.data.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.data.get("num_workers", 4),
        collate_fn=collate_residue_batch, drop_last=True, pin_memory=True,
    )
    if is_main_process():
        logger.info("Train: %d samples, %d batches/rank, %d GPUs (effective batch=%d)",
                    len(train_ds), len(train_loader), world_size,
                    cfg.data.batch_size * world_size)

    # --- Optimizer ---
    optimizer = build_optimizer(raw_model, cfg)

    # --- Resume ---
    resume_epoch, resume_step = 0, 0
    if args.resume:
        ckpt_path, resume_epoch, resume_step = find_resume_checkpoint(output_dir)
        if ckpt_path is not None:
            ckpt_data = torch.load(ckpt_path, map_location=device)
            raw_model.load_state_dict(ckpt_data["model"])
            if "optimizer" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer"])
            logger.info("Resume: loaded %s (epoch=%d, step=%d)",
                        ckpt_path.name, resume_epoch, resume_step)
            del ckpt_data
        else:
            logger.info("Resume: no validated checkpoint; training from scratch")

    # --- Sliding-window eval ---
    sw_cfg = cfg.get("sliding_window_eval", {})
    sw_enabled = sw_cfg.get("enabled", False)
    sw_max_samples = sw_cfg.get("max_samples", 1000)
    sw_stride = sw_cfg.get("stride", 0)
    sw_stride_ratio = sw_cfg.get("stride_ratio", 0.2)
    sw_topk = sw_cfg.get("topk", 10)
    sw_step_size = sw_cfg.get("window_step", 30)
    sw_max_window = sw_cfg.get("max_window", 390)
    sw_window_sizes = list(range(sw_step_size, sw_max_window + 1, sw_step_size))

    sw_valid_records = None
    sw_eval_dir = output_dir / "eval_results"
    if sw_enabled and is_main_process():
        sw_eval_dir.mkdir(parents=True, exist_ok=True)
        valid_file = cfg.data.get("valid_file")
        if valid_file:
            sw_valid_records = load_valid_data(
                valid_file, max_seq_len=cfg.data.get("max_seq_len", 1024),
                max_samples=sw_max_samples,
            )
            logger.info("SW eval: %d samples, windows=%s, stride=%d, topk=%d",
                        len(sw_valid_records), sw_window_sizes, sw_stride, sw_topk)

    def run_sw_eval(ckpt_path: str, ckpt_name: str):
        if sw_valid_records is None:
            return
        results = []
        for rec in sw_valid_records:
            r = evaluate_sample_residue(
                raw_model, rec, device, sw_window_sizes, sw_stride, sw_topk,
                stride_ratio=sw_stride_ratio,
            )
            if r is not None:
                results.append(r)
        if not results:
            return
        metrics = aggregate_metrics(results, sw_topk)
        logger.info("  SW eval %s: top1_iou=%.4f  best_iou_top%d=%.4f  hit@%d=%.4f",
                    ckpt_name, metrics["top1_iou_mean"],
                    sw_topk, metrics[f"best_iou_in_top{sw_topk}_mean"],
                    sw_topk, metrics[f"hit_at_{sw_topk}"])
        per_sample = [{
            "protein_id": r["protein_id"],
            "kind": r["kind"],
            "interpro_id": r["interpro_id"],
            "function_text": r["function_text"],
            "seq_len": r["seq_len"],
            "gt_start": r["gt_start"],
            "gt_end": r["gt_end"],
            "gt_len": r["gt_len"],
            "top1_iou": r["top1_iou"],
            "best_iou_in_topk": r["best_iou_in_topk"],
            "hit_at_k": r["hit_at_k"],
            "topk": r["topk_details"],
        } for r in results]
        with open(sw_eval_dir / f"{ckpt_name}.json", "w") as f:
            json.dump({
                "checkpoint": ckpt_path, "name": ckpt_name,
                "metrics": {k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                            for k, v in metrics.items()},
                "per_sample": per_sample,
            }, f, indent=2, ensure_ascii=False)

    # --- Train ---
    save_every_steps = cfg.train.get("save_every_steps", 0)
    aux_iou_weight = float(cfg.get("aux_iou_weight", 0.0))
    start_epoch = resume_epoch if resume_epoch > 0 else 1

    for epoch in range(start_epoch, cfg.train.num_epoch + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        epoch_start_step = resume_step if epoch == resume_epoch else 0

        t0 = time.time()
        train_loss, train_bce, train_iou = train_one_epoch(
            model, raw_model, train_loader, optimizer, epoch, cfg, device,
            output_dir, save_every_steps,
            sw_eval_fn=run_sw_eval if (sw_enabled and is_main_process()) else None,
            start_step=epoch_start_step,
            aux_iou_weight=aux_iou_weight,
        )
        if is_main_process():
            logger.info("Epoch %d  loss=%.4f  bce=%.4f  iou=%.4f  %.1fs",
                        epoch, train_loss, train_bce, train_iou, time.time() - t0)
            ckpt_name = f"ckpt_epoch_{epoch}"
            ckpt_path = output_dir / f"{ckpt_name}.pth"
            torch.save({"epoch": epoch,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict()}, ckpt_path)
            if sw_enabled:
                model.eval()
                run_sw_eval(str(ckpt_path), ckpt_name)

    if is_main_process():
        torch.save({"epoch": cfg.train.num_epoch, "model": raw_model.state_dict()},
                   output_dir / "final_model.pth")
        logger.info("Done.")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
