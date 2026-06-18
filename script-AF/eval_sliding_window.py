#!/usr/bin/env python3
"""
Sliding window evaluation for region-text contrastive model.

For each sample in valid set:
  1. Encode full protein -> per-residue features
  2. Slide windows of different sizes across the protein
  3. Each window -> attention head -> region feature
  4. Encode function_text -> text feature
  5. Compute similarity between each window and text
  6. Take top-K windows by similarity
  7. Compute overlap with ground truth region

Usage:
    python script/eval_sliding_window.py \
        --config config/region_contrast/region_contrast_esm2.yaml \
        --checkpoint scratch/region_contrast_output/best_model.pth \
        --window_sizes 30,60,90,120 \
        --stride 10 \
        --topk 10
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import yaml
from easydict import EasyDict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchdrug import core
from protst import data as protst_data
from protst import model as protst_model

from script.run_region_contrast import (
    TextEncoder, RegionAttentionHead, RegionTextContrastModel,
    load_config, set_seed,
)

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--checkpoint", required=True, nargs="+",
                        help="One or more checkpoint .pth files, or a directory containing them")
    parser.add_argument("--valid_file", default=None, help="Override valid file from config")
    parser.add_argument("--window_sizes", default="30,60,90,120",
                        help="Comma-separated window sizes")
    parser.add_argument("--stride", type=int, default=10,
                        help="Sliding window stride")
    parser.add_argument("--topk", type=int, default=10,
                        help="Top-K predictions to evaluate")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Max samples to evaluate (0=all)")
    parser.add_argument("--output_dir", default=None, help="Output directory for results")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_checkpoints(checkpoint_args: list[str]) -> list[str]:
    """Resolve checkpoint paths: support files, directories, and globs."""
    import glob
    paths = []
    for arg in checkpoint_args:
        if os.path.isdir(arg):
            # Find all .pth files in directory
            found = sorted(glob.glob(os.path.join(arg, "*.pth")))
            paths.extend(found)
        elif os.path.isfile(arg):
            paths.append(arg)
        else:
            # Try glob
            found = sorted(glob.glob(arg))
            paths.extend(found)
    return paths


def compute_overlap(pred_start, pred_end, gt_start, gt_end):
    """
    Compute overlap metrics between predicted and ground truth intervals.
    All are 0-based, end exclusive: [start, end)
    """
    inter_start = max(pred_start, gt_start)
    inter_end = min(pred_end, gt_end)
    intersection = max(0, inter_end - inter_start)

    pred_len = pred_end - pred_start
    gt_len = gt_end - gt_start
    union = pred_len + gt_len - intersection

    iou = intersection / max(union, 1)
    recall = intersection / max(gt_len, 1)       # how much of GT is covered
    precision = intersection / max(pred_len, 1)   # how much of pred is in GT

    return {
        "iou": iou,
        "recall": recall,
        "precision": precision,
        "intersection": intersection,
    }


def load_valid_data(jsonl_gz_path: str, max_seq_len: int = 1024, max_samples: int = 0,
                    proportional: bool = True):
    """
    Load validation data as raw records.

    If max_samples > 0 and proportional=True:
      - Maintain domain/site ratio from the full dataset
      - Within each kind, sample evenly across function_texts (maximize coverage)
    """
    all_records = []
    with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            seq = rec["full_sequence"]
            start = int(rec["start"]) - 1
            end = int(rec["end"])

            if len(seq) > max_seq_len:
                region_center = (start + end) // 2
                half = max_seq_len // 2
                win_start = max(0, region_center - half)
                win_end = win_start + max_seq_len
                if win_end > len(seq):
                    win_end = len(seq)
                    win_start = max(0, win_end - max_seq_len)
                start = start - win_start
                end = end - win_start
                seq = seq[win_start:win_end]
                start = max(0, min(start, len(seq)))
                end = max(start + 1, min(end, len(seq)))

            all_records.append({
                "sequence": seq,
                "gt_start": start,
                "gt_end": end,
                "function_text": rec["function_text"],
                "kind": rec.get("kind", ""),
                "interpro_id": rec.get("interpro_id", ""),
                "protein_id": rec.get("protein_id", ""),
            })

    if max_samples <= 0 or max_samples >= len(all_records):
        return all_records

    if not proportional:
        import random
        return random.sample(all_records, max_samples)

    # Proportional sampling: maintain kind ratio, spread across function_texts
    import random
    from collections import defaultdict

    by_kind = defaultdict(lambda: defaultdict(list))
    kind_counts = defaultdict(int)
    for rec in all_records:
        by_kind[rec["kind"]][rec["function_text"]].append(rec)
        kind_counts[rec["kind"]] += 1

    total = len(all_records)
    sampled = []

    for kind, ft_groups in by_kind.items():
        # Budget for this kind (proportional to its share)
        kind_budget = int(max_samples * kind_counts[kind] / total)
        kind_budget = max(1, kind_budget)

        # Spread evenly across function_texts: round-robin
        ft_keys = sorted(ft_groups.keys())
        per_ft = max(1, kind_budget // len(ft_keys))
        remainder = kind_budget - per_ft * len(ft_keys)

        for i, ft in enumerate(ft_keys):
            pool = ft_groups[ft]
            n = per_ft + (1 if i < remainder else 0)
            n = min(n, len(pool))
            sampled.extend(random.sample(pool, n))

    # Trim to exact max_samples if slightly over
    if len(sampled) > max_samples:
        sampled = random.sample(sampled, max_samples)

    random.shuffle(sampled)
    logger.info("Proportional sampling: %d samples (domain=%d, site=%d, %d function_texts)",
                len(sampled),
                sum(1 for r in sampled if r["kind"] == "domain"),
                sum(1 for r in sampled if r["kind"] == "site"),
                len(set(r["function_text"] for r in sampled)))
    return sampled


def build_model_from_checkpoint(cfg, ckpt_path: str, device):
    """Build model and load trained checkpoint."""
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)

    text_encoder = TextEncoder(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )

    model = RegionTextContrastModel(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        num_attn_heads=cfg.get("num_attn_heads", 4),
    )

    # Load trained weights
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    logger.info("Loaded checkpoint from %s (epoch %d)", ckpt_path, state.get("epoch", -1))
    if "val" in state:
        logger.info("Checkpoint val metrics: %s", state["val"])

    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def encode_protein_residues(model, sequence: str, device):
    """
    Encode a single protein -> per-residue features.
    Returns: residue_feature [L, D]
    """
    protein = protst_data.Protein.from_sequence(
        sequence, atom_feature=None, bond_feature=None
    )
    graph = protst_data.Protein.pack([protein]).to(device)
    output = model.protein_model(graph, graph.residue_feature.float())
    return output["residue_feature"]  # [L, D]


@torch.no_grad()
def encode_text(model, function_text: str, device):
    """
    Encode a single function_text -> text feature [D].
    """
    tokenizer = model.text_encoder.tokenizer
    text_ids = torch.tensor(
        tokenizer.encode(
            function_text, max_length=128, truncation=True, add_special_tokens=False
        ),
        dtype=torch.long,
    ).unsqueeze(0).to(device)  # [1, T]

    text_feature = model.text_encoder(text_ids)  # [1, D]
    text_feature = F.normalize(text_feature, dim=-1)
    return text_feature.squeeze(0)  # [D]


@torch.no_grad()
def score_sliding_windows(model, residue_feature, text_feature,
                          seq_len: int, window_sizes: list[int],
                          stride: int = 0, stride_ratio: float = 0.2):
    """
    Slide windows across residue_feature, score each against text_feature.

    stride: fixed stride (if > 0, overrides stride_ratio)
    stride_ratio: stride = window_size * stride_ratio (default 20%)

    Returns: list of (start, end, window_size, similarity) sorted by similarity desc.
    """
    logit_scale = model.logit_scale.exp().clamp(max=100.0).item()
    results = []

    for win_size in window_sizes:
        if win_size > seq_len:
            continue
        # Per-window stride: fixed or proportional
        if stride > 0:
            win_stride = stride
        else:
            win_stride = max(1, int(win_size * stride_ratio))

        for start in range(0, seq_len - win_size + 1, win_stride):
            end = start + win_size
            # Extract window features and run through attention head
            window_feat = residue_feature[start:end]  # [win_size, D]
            region_feat = model.region_attn.forward_single(window_feat)  # [D]
            region_feat = F.normalize(region_feat.unsqueeze(0), dim=-1).squeeze(0)

            sim = logit_scale * (region_feat @ text_feature).item()
            results.append({
                "start": start,
                "end": end,
                "window_size": win_size,
                "similarity": sim,
            })

    # Sort by similarity descending
    results.sort(key=lambda x: -x["similarity"])
    return results


def evaluate_sample(model, record: dict, device,
                    window_sizes: list[int], stride: int, topk: int,
                    stride_ratio: float = 0.2):
    """
    Evaluate one sample: sliding window prediction vs ground truth.
    """
    seq = record["sequence"]
    seq_len = len(seq)
    gt_start = record["gt_start"]
    gt_end = record["gt_end"]

    # Encode protein and text
    residue_feature = encode_protein_residues(model, seq, device)
    text_feature = encode_text(model, record["function_text"], device)

    # Score all sliding windows (stride=0 means use stride_ratio)
    all_windows = score_sliding_windows(
        model, residue_feature, text_feature, seq_len, window_sizes,
        stride=stride, stride_ratio=stride_ratio,
    )

    if not all_windows:
        return None

    # Top-K predictions
    topk_windows = all_windows[:topk]

    # Compute overlap for each top-K prediction
    topk_results = []
    for w in topk_windows:
        overlap = compute_overlap(w["start"], w["end"], gt_start, gt_end)
        topk_results.append({**w, **overlap})

    # Best metrics among top-K
    best_iou = max(r["iou"] for r in topk_results)
    best_recall = max(r["recall"] for r in topk_results)
    best_precision = max(r["precision"] for r in topk_results)

    # Hit@K: does any top-K prediction overlap with GT?
    hit = any(r["intersection"] > 0 for r in topk_results)

    # IoU of the #1 prediction
    top1_iou = topk_results[0]["iou"]
    top1_recall = topk_results[0]["recall"]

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
        "top1_iou": top1_iou,
        "top1_recall": top1_recall,
        "top1_precision": topk_results[0]["precision"],
        "best_iou_in_topk": best_iou,
        "best_recall_in_topk": best_recall,
        "best_precision_in_topk": best_precision,
        "hit_at_k": hit,
        "topk_details": topk_results,
    }


def aggregate_metrics(all_results: list[dict], topk: int) -> dict:
    """Compute aggregate metrics from per-sample results."""
    metrics = {
        "top1_iou_mean": np.mean([r["top1_iou"] for r in all_results]),
        "top1_recall_mean": np.mean([r["top1_recall"] for r in all_results]),
        "top1_precision_mean": np.mean([r["top1_precision"] for r in all_results]),
        f"best_iou_in_top{topk}_mean": np.mean([r["best_iou_in_topk"] for r in all_results]),
        f"best_recall_in_top{topk}_mean": np.mean([r["best_recall_in_topk"] for r in all_results]),
        f"hit_at_{topk}": np.mean([r["hit_at_k"] for r in all_results]),
    }

    # Breakdown by kind
    by_kind = defaultdict(list)
    for r in all_results:
        by_kind[r["kind"]].append(r)
    for kind, results in by_kind.items():
        metrics[f"{kind}/top1_iou_mean"] = np.mean([r["top1_iou"] for r in results])
        metrics[f"{kind}/top1_recall_mean"] = np.mean([r["top1_recall"] for r in results])
        metrics[f"{kind}/best_iou_in_top{topk}_mean"] = np.mean([r["best_iou_in_topk"] for r in results])
        metrics[f"{kind}/hit_at_{topk}"] = np.mean([r["hit_at_k"] for r in results])
        metrics[f"{kind}/count"] = len(results)

    # Breakdown by IoU thresholds
    for thresh in [0.1, 0.3, 0.5, 0.6, 0.7]:
        metrics[f"top1_iou>={thresh}"] = np.mean([r["top1_iou"] >= thresh for r in all_results])
        metrics[f"best_iou_top{topk}>={thresh}"] = np.mean(
            [r["best_iou_in_topk"] >= thresh for r in all_results]
        )

    return metrics


def eval_one_checkpoint(model, ckpt_path: str, records: list[dict], device,
                        window_sizes: list[int], stride: int, topk: int):
    """Load checkpoint into model, evaluate, return metrics."""
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    model.eval()
    epoch = state.get("epoch", -1)
    ckpt_name = os.path.basename(ckpt_path)
    logger.info("Evaluating %s (epoch %d) on %d samples ...", ckpt_name, epoch, len(records))

    all_results = []
    for rec in tqdm(records, desc=f"  {ckpt_name}", ncols=120):
        result = evaluate_sample(model, rec, device, window_sizes, stride, topk)
        if result is not None:
            all_results.append(result)

    metrics = aggregate_metrics(all_results, topk)
    return epoch, metrics, all_results


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(args.seed)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    window_sizes = [int(x) for x in args.window_sizes.split(",")]
    logger.info("Window sizes: %s, stride: %d, topk: %d", window_sizes, args.stride, args.topk)

    # Resolve checkpoints
    ckpt_paths = resolve_checkpoints(args.checkpoint)
    if not ckpt_paths:
        logger.error("No checkpoint files found: %s", args.checkpoint)
        return
    logger.info("Found %d checkpoints: %s", len(ckpt_paths),
                [os.path.basename(p) for p in ckpt_paths])

    # Build model (weights will be overwritten per checkpoint)
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)
    text_encoder = TextEncoder(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )
    model = RegionTextContrastModel(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        num_attn_heads=cfg.get("num_attn_heads", 4),
    )
    model = model.to(device)

    # Load data (once, reuse for all checkpoints)
    valid_file = args.valid_file or cfg.data.valid_file
    records = load_valid_data(
        valid_file,
        max_seq_len=cfg.data.get("max_seq_len", 1024),
        max_samples=args.max_samples,
    )
    logger.info("Loaded %d validation samples", len(records))

    # Output dir
    output_dir = Path(args.output_dir or cfg.output_dir).expanduser() / "eval_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate each checkpoint
    summary_rows = []

    for ckpt_path in ckpt_paths:
        t0 = time.time()
        epoch, metrics, all_results = eval_one_checkpoint(
            model, ckpt_path, records, device, window_sizes, args.stride, args.topk
        )
        elapsed = time.time() - t0
        ckpt_name = os.path.basename(ckpt_path)

        # Print metrics
        logger.info("\n" + "=" * 60)
        logger.info("%s (epoch %d) — %d samples, %.1fs:", ckpt_name, epoch, len(all_results), elapsed)
        logger.info("=" * 60)
        for k, v in metrics.items():
            if isinstance(v, float):
                logger.info("  %-40s %.4f", k, v)
            else:
                logger.info("  %-40s %s", k, v)

        # Save per-checkpoint results
        result_path = output_dir / f"{Path(ckpt_name).stem}.json"
        result_output = {
            "checkpoint": ckpt_path,
            "epoch": epoch,
            "config": {
                "window_sizes": window_sizes,
                "stride": args.stride,
                "topk": args.topk,
                "valid_file": valid_file,
                "num_samples": len(all_results),
            },
            "metrics": {k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                        for k, v in metrics.items()},
            "per_sample": [{k: v for k, v in r.items() if k != "topk_details"}
                           for r in all_results],
        }
        with open(result_path, "w") as f:
            json.dump(result_output, f, indent=2, ensure_ascii=False)

        # Collect summary row
        summary_rows.append({
            "checkpoint": ckpt_name,
            "epoch": epoch,
            **{k: float(v) if isinstance(v, (float, np.floating)) else int(v)
               for k, v in metrics.items()},
        })

    # Print comparison table
    if len(summary_rows) > 1:
        logger.info("\n" + "=" * 80)
        logger.info("COMPARISON ACROSS CHECKPOINTS")
        logger.info("=" * 80)
        header_keys = ["checkpoint", "epoch", "top1_iou_mean", f"best_iou_in_top{args.topk}_mean",
                       f"hit_at_{args.topk}", "top1_recall_mean"]
        header = " | ".join(f"{k:>20s}" for k in header_keys)
        logger.info(header)
        logger.info("-" * len(header))
        for row in summary_rows:
            vals = []
            for k in header_keys:
                v = row.get(k, "")
                if isinstance(v, float):
                    vals.append(f"{v:>20.4f}")
                else:
                    vals.append(f"{str(v):>20s}")
            logger.info(" | ".join(vals))

    # Save summary
    summary_path = output_dir / "comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)
    logger.info("\nAll results saved to %s", output_dir)


if __name__ == "__main__":
    main()
