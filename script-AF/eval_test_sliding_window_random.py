#!/usr/bin/env python3
"""
Random baseline for sliding-window region localization.

Sliding window enumeration is identical to script/eval_sliding_window.py
(same window_sizes + stride_ratio/stride), but instead of scoring windows
against the text feature, we uniformly randomly sample `topk` windows and
treat the first as top-1. Produces JSON in the same format as the model
eval so it can be aggregated by summarize_eval.py.

Usage:
    python script/eval_test_sliding_window_random.py \
        --config config/region_contrast/region_contrast_esm2.yaml \
        --test_file .../test.jsonl.gz \
        --output_dir scratch/region_contrast_output/test_eval_results_random \
        --topk 10 --seed 42
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from script.run_region_contrast import load_config, set_seed
from script.eval_sliding_window import (
    load_valid_data, compute_overlap, aggregate_metrics,
)

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--test_file", default=None,
                   help="Test JSONL.GZ (overrides config)")
    p.add_argument("--output_dir", required=True,
                   help="Directory for the JSON result(s)")
    p.add_argument("--output_name", default="random_baseline",
                   help="JSON filename stem (without .json)")
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--window_step", type=int, default=30)
    p.add_argument("--max_window", type=int, default=390)
    p.add_argument("--stride", type=int, default=0)
    p.add_argument("--stride_ratio", type=float, default=0.2)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def enumerate_windows(seq_len: int, window_sizes: list[int],
                      stride: int, stride_ratio: float):
    """Same enumeration as score_sliding_windows(), without scoring."""
    windows = []
    for win_size in window_sizes:
        if win_size > seq_len:
            continue
        win_stride = stride if stride > 0 else max(1, int(win_size * stride_ratio))
        for start in range(0, seq_len - win_size + 1, win_stride):
            windows.append({
                "start": start,
                "end": start + win_size,
                "window_size": win_size,
            })
    return windows


def evaluate_sample_random(record: dict, window_sizes: list[int],
                           stride: int, stride_ratio: float, topk: int,
                           rng: random.Random):
    seq_len = len(record["sequence"])
    gt_start = record["gt_start"]
    gt_end = record["gt_end"]

    all_windows = enumerate_windows(seq_len, window_sizes, stride, stride_ratio)
    if not all_windows:
        return None

    k = min(topk, len(all_windows))
    picked = rng.sample(all_windows, k)

    topk_results = []
    for w in picked:
        overlap = compute_overlap(w["start"], w["end"], gt_start, gt_end)
        topk_results.append({
            "start": w["start"],
            "end": w["end"],
            "window_size": w["window_size"],
            "similarity": 0.0,
            **overlap,
        })

    best_iou = max(r["iou"] for r in topk_results)
    best_recall = max(r["recall"] for r in topk_results)
    best_precision = max(r["precision"] for r in topk_results)
    hit = any(r["intersection"] > 0 for r in topk_results)

    top1 = topk_results[0]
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
        "top1_start": top1["start"],
        "top1_end": top1["end"],
        "top1_window_size": top1["window_size"],
        "top1_similarity": top1["similarity"],
        "top1_iou": top1["iou"],
        "top1_recall": top1["recall"],
        "top1_precision": top1["precision"],
        "best_iou_in_topk": best_iou,
        "best_recall_in_topk": best_recall,
        "best_precision_in_topk": best_precision,
        "hit_at_k": hit,
        "topk_details": topk_results,
    }


def save_result(out_path: Path, name: str, results: list, metrics: dict,
                args, window_sizes: list[int], test_file: str):
    per_sample = []
    for r in results:
        per_sample.append({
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
        })
    with open(out_path, "w") as f:
        json.dump({
            "checkpoint": "random_baseline",
            "name": name,
            "config": {
                "window_sizes": window_sizes,
                "stride": args.stride,
                "stride_ratio": args.stride_ratio,
                "topk": args.topk,
                "seed": args.seed,
                "test_file": test_file,
                "num_samples": len(results),
            },
            "metrics": {
                k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                for k, v in metrics.items()
            },
            "per_sample": per_sample,
        }, f, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    cfg = load_config(args.config)
    set_seed(args.seed)
    rng = random.Random(args.seed)

    window_sizes = list(range(args.window_step, args.max_window + 1,
                              args.window_step))
    logger.info("Window sizes: %s, stride: %d (ratio=%.2f), topk: %d, seed: %d",
                window_sizes, args.stride, args.stride_ratio, args.topk, args.seed)

    test_file = args.test_file or cfg.data.get("valid_file")
    logger.info("Loading test data from %s ...", test_file)
    records = load_valid_data(
        test_file,
        max_seq_len=cfg.data.get("max_seq_len", 1024),
        max_samples=args.max_samples,
    )
    logger.info("Test records loaded: %d", len(records))

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.output_name}.json"

    t0 = time.time()
    results = []
    for rec in tqdm(records, desc="random-baseline", ncols=120):
        r = evaluate_sample_random(
            rec, window_sizes, args.stride, args.stride_ratio, args.topk, rng,
        )
        if r is not None:
            results.append(r)

    if not results:
        logger.error("No results produced.")
        sys.exit(1)

    metrics = aggregate_metrics(results, args.topk)
    save_result(out_json, args.output_name, results, metrics,
                args, window_sizes, test_file)

    elapsed = time.time() - t0
    logger.info(
        "done in %.1fs (%d samples) -> top1_iou=%.4f  best_iou@%d=%.4f  hit@%d=%.4f",
        elapsed, len(results),
        metrics["top1_iou_mean"],
        args.topk, metrics[f"best_iou_in_top{args.topk}_mean"],
        args.topk, metrics[f"hit_at_{args.topk}"],
    )
    logger.info("Saved: %s", out_json)


if __name__ == "__main__":
    main()
