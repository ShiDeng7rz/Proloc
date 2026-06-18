#!/usr/bin/env python3
"""
Summarize sliding-window eval results across all checkpoints.

Usage:
    python script/summarize_eval.py <eval_results_dir> [--sort METRIC] [--top N] [--csv out.csv]

Examples:
    python script/summarize_eval.py scratch/region_contrast_output/eval_results/
    python script/summarize_eval.py scratch/region_contrast_output/eval_results/ --sort best_iou_in_top10_mean
    python script/summarize_eval.py scratch/region_contrast_output/eval_results/ --sort site/top1_iou_mean --top 5
    python script/summarize_eval.py scratch/region_contrast_output/eval_results/ --csv results.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def parse_epoch_step(name: str):
    """Extract (epoch, step) for sorting. step=9999 for end-of-epoch checkpoints."""
    m = re.match(r"ckpt_ep(\d+)_step(\d+)", name)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"ckpt_epoch_(\d+)", name)
    if m:
        return int(m.group(1)), 9999
    return 0, 0


def compute_topk_avg_metrics(per_sample):
    """Compute mean of top-K average iou/precision/recall across all samples."""
    avg_ious, avg_precs, avg_recalls = [], [], []
    for s in per_sample:
        topk = s.get("topk", [])
        if not topk:
            continue
        avg_ious.append(sum(t["iou"] for t in topk) / len(topk))
        avg_precs.append(sum(t["precision"] for t in topk) / len(topk))
        avg_recalls.append(sum(t["recall"] for t in topk) / len(topk))
    if not avg_ious:
        return {}
    n = len(avg_ious)
    return {
        "top10_avg_iou": sum(avg_ious) / n,
        "top10_avg_prec": sum(avg_precs) / n,
        "top10_avg_recall": sum(avg_recalls) / n,
    }


def load_results(eval_dir: Path):
    rows = []
    for f in sorted(eval_dir.glob("*.json")):
        with open(f) as fh:
            data = json.load(fh)
        name = data.get("name", f.stem)
        epoch, step = parse_epoch_step(name)
        row = {"name": name, "epoch": epoch, "step": step}
        row.update(data["metrics"])
        if "per_sample" in data:
            row.update(compute_topk_avg_metrics(data["per_sample"]))
        rows.append(row)
    return rows


def print_table(rows, sort_key, top_n):
    # Key columns to display
    display_cols = [
        ("name",                       "checkpoint",    "s",  20),
        ("top1_iou_mean",              "top1_iou",      ".4f", 9),
        ("best_iou_in_top10_mean",     "best@10",       ".4f", 9),
        ("hit_at_10",                  "hit@10",        ".4f", 9),
        ("top1_precision_mean",        "prec",          ".4f", 9),
        ("top1_recall_mean",           "recall",        ".4f", 9),
        ("domain/top1_iou_mean",       "dom_iou",       ".4f", 9),
        ("domain/best_iou_in_top10_mean", "dom_b@10",   ".4f", 9),
        ("top10_avg_iou",              "avg_iou@10",    ".4f", 10),
        ("top10_avg_prec",             "avg_pr@10",     ".4f", 10),
        ("top10_avg_recall",           "avg_rc@10",     ".4f", 10),
        ("site/top1_iou_mean",         "site_iou",      ".4f", 9),
        ("site/best_iou_in_top10_mean",  "site_b@10",   ".4f", 9),
    ]

    # Sort
    if sort_key in ("epoch", "step", "name"):
        rows.sort(key=lambda r: (r["epoch"], r["step"]))
    else:
        rows.sort(key=lambda r: r.get(sort_key, 0), reverse=True)

    if top_n > 0:
        rows = rows[:top_n]

    # Header
    header = ""
    for key, label, fmt, width in display_cols:
        header += f"{label:>{width}}"
    print(header)
    print("-" * len(header))

    # Rows
    best_vals = {}
    for key, _, _, _ in display_cols:
        if key == "name":
            continue
        vals = [r.get(key, 0) for r in rows]
        if vals:
            best_vals[key] = max(vals)

    for row in rows:
        line = ""
        for key, label, fmt, width in display_cols:
            val = row.get(key, "")
            if key == "name":
                cell = f"{val:>{width}}"
            else:
                cell = f"{val:{fmt}}"
                if val == best_vals.get(key):
                    cell = f"*{cell}"
                cell = f"{cell:>{width}}"
            line += cell
        print(line)

    # Summary
    print()
    if sort_key not in ("epoch", "step", "name"):
        best = rows[0] if rows else None
        if best:
            print(f"Best by {sort_key}: {best['name']} = {best.get(sort_key, 'N/A'):.4f}")


def save_csv(rows, csv_path: str):
    import csv
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Summarize eval results across checkpoints")
    parser.add_argument("eval_dir", type=str, help="Path to eval_results directory")
    parser.add_argument("--sort", type=str, default="top1_iou_mean",
                        help="Metric to sort by (default: top1_iou_mean). Use 'time' for chronological order.")
    parser.add_argument("--top", type=int, default=0, help="Show only top N results (0=all)")
    parser.add_argument("--csv", type=str, default="", help="Save full results to CSV file")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    if not eval_dir.is_dir():
        print(f"Error: {eval_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    rows = load_results(eval_dir)
    if not rows:
        print("No eval results found.", file=sys.stderr)
        sys.exit(1)

    print(f"\n{len(rows)} checkpoints from {eval_dir}\n")

    sort_key = "epoch" if args.sort == "time" else args.sort
    print_table(rows, sort_key, args.top)

    if args.csv:
        # Sort chronologically for CSV
        rows.sort(key=lambda r: (r["epoch"], r["step"]))
        save_csv(rows, args.csv)


if __name__ == "__main__":
    main()
