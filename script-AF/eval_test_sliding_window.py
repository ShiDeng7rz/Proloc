#!/usr/bin/env python3
"""
Run sliding window evaluation on the TEST set for all ProtST region-contrast
checkpoints, producing JSON files in the exact same format as the train-time
eval_results/ directory (including `topk` details per sample), so they can be
aggregated by script/summarize_eval.py into a test_results.csv.

Usage (single GPU):
    python script/eval_test_sliding_window.py \
        --config config/region_contrast/region_contrast_esm2.yaml \
        --ckpt_dir scratch/region_contrast_output \
        --test_file /home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit/test.jsonl.gz \
        --output_subdir test_eval_results \
        --max_samples 0              # 0 = use all test records
        --ckpt_glob 'ckpt_*.pth'     # or 'ckpt_epoch_*.pth' for end-of-epoch only

Usage (multi-GPU via torchrun, e.g. 4 GPUs):
    torchrun --nproc_per_node=4 script/eval_test_sliding_window.py \
        --config config/region_contrast/region_contrast_esm2.yaml \
        --ckpt_dir scratch/region_contrast_output \
        --ckpt_glob 'ckpt_ep4_step800.pth' \
        --output_subdir test_eval_results
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchdrug import core

from script.run_region_contrast import (
    TextEncoder, RegionTextContrastModel, load_config, set_seed,
)
from script.eval_sliding_window import (
    load_valid_data, evaluate_sample, aggregate_metrics,
)

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--ckpt_dir", required=True,
                        help="Directory containing ckpt_*.pth files")
    parser.add_argument("--ckpt_glob", default="ckpt_*.pth",
                        help="Glob pattern for checkpoints (default: ckpt_*.pth)")
    parser.add_argument("--test_file", default=None,
                        help="Test JSONL.GZ file (overrides config)")
    parser.add_argument("--output_subdir", default="test_eval_results",
                        help="Subdir under ckpt_dir to save JSON results")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Max test samples (0 = all). Proportional sampling by kind.")
    parser.add_argument("--window_step", type=int, default=30)
    parser.add_argument("--max_window", type=int, default=390)
    parser.add_argument("--stride", type=int, default=0,
                        help="Fixed stride; 0 means use stride_ratio")
    parser.add_argument("--stride_ratio", type=float, default=0.2)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip checkpoints that already have an output JSON")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def setup_distributed():
    """Init DDP if launched with torchrun. Returns (local_rank, rank, world_size, is_distributed)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        return local_rank, rank, world_size, True
    return 0, 0, 1, False


def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def parse_epoch_step(name: str):
    """For sorting checkpoints chronologically."""
    m = re.match(r"ckpt_ep(\d+)_step(\d+)", name)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"ckpt_epoch_(\d+)", name)
    if m:
        return int(m.group(1)), 9999
    return 0, 0


def save_result_like_training(out_path: Path, ckpt_path: str, ckpt_name: str,
                               results: list, metrics: dict):
    """
    Save JSON in the EXACT same format as run_region_contrast.run_sw_eval:
        {
          "checkpoint": ..., "name": ...,
          "metrics": {...},
          "per_sample": [{..., "topk": [top-K windows]}]
        }
    """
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
            "checkpoint": ckpt_path,
            "name": ckpt_name,
            "metrics": {
                k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                for k, v in metrics.items()
            },
            "per_sample": per_sample,
        }, f, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    cfg = load_config(args.config)
    set_seed(args.seed)

    # --- Distributed setup ---
    local_rank, rank, world_size, distributed = setup_distributed()
    if distributed:
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not is_main():
        logging.getLogger().setLevel(logging.WARNING)

    logger.info("Device: %s  distributed=%s  world_size=%d  rank=%d",
                device, distributed, world_size, rank)

    # Window sizes
    window_sizes = list(range(args.window_step, args.max_window + 1, args.window_step))
    logger.info("Window sizes: %s, stride: %d (ratio=%.2f), topk: %d",
                window_sizes, args.stride, args.stride_ratio, args.topk)

    # Resolve checkpoints
    ckpt_dir = Path(args.ckpt_dir).expanduser()
    ckpt_paths = sorted(glob.glob(str(ckpt_dir / args.ckpt_glob)))
    # Filter out final_model and other non-training ckpts unless explicitly matched
    ckpt_paths = [p for p in ckpt_paths
                  if re.match(r"ckpt_(ep\d+_step\d+|epoch_\d+)\.pth", Path(p).name)]
    ckpt_paths.sort(key=lambda p: parse_epoch_step(Path(p).stem))
    if not ckpt_paths:
        logger.error("No checkpoints matched %s/%s", ckpt_dir, args.ckpt_glob)
        sys.exit(1)
    logger.info("Found %d checkpoints", len(ckpt_paths))

    # Output dir (only main rank creates)
    out_dir = ckpt_dir / args.output_subdir
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output: %s", out_dir)

    # Load test data once (reused across all checkpoints)
    test_file = args.test_file or cfg.data.get("valid_file")
    logger.info("Loading test data from %s ...", test_file)
    records = load_valid_data(
        test_file,
        max_seq_len=cfg.data.get("max_seq_len", 1024),
        max_samples=args.max_samples,
    )
    logger.info("Test records loaded: %d (global)", len(records))

    # Shard records across ranks (strided split for even difficulty distribution)
    if distributed:
        my_records = records[rank::world_size]
        logger.info("Rank %d: processing %d / %d records",
                    rank, len(my_records), len(records))
    else:
        my_records = records

    # Build model (once)
    logger.info("Building model ...")
    protein_class = cfg.protein_model.get("class", "")
    if protein_class in ("ProtT5Local", "ProtBertLocal"):
        from script.run_region_contrast_hf import build_model as _hf_build_model
        model = _hf_build_model(cfg, device)
    else:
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
    model.eval()

    # Evaluate each checkpoint
    for ckpt_path in ckpt_paths:
        ckpt_name = Path(ckpt_path).stem
        out_json = out_dir / f"{ckpt_name}.json"
        if args.skip_existing and out_json.exists() and is_main():
            logger.info("Skip %s (already exists)", ckpt_name)
            continue

        # Load weights (all ranks)
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)
        model.eval()
        del state
        if is_main():
            logger.info("[%s] evaluating on %d samples (global), %d per rank x %d ranks",
                        ckpt_name, len(records), len(my_records), world_size)

        t0 = time.time()
        local_results = []
        pbar = tqdm(my_records, desc=f"{ckpt_name}[r{rank}]", ncols=120,
                    disable=not is_main())
        for rec in pbar:
            r = evaluate_sample(
                model, rec, device, window_sizes,
                stride=args.stride, topk=args.topk,
                stride_ratio=args.stride_ratio,
            )
            if r is not None:
                local_results.append(r)
        pbar.close()

        # Gather results from all ranks to main
        if distributed:
            dist.barrier()
            gathered = [None] * world_size if is_main() else None
            dist.gather_object(local_results, gathered, dst=0)
            if is_main():
                all_results = []
                for chunk in gathered:
                    all_results.extend(chunk)
            else:
                all_results = None
        else:
            all_results = local_results

        # Only main rank writes the JSON
        if is_main():
            if not all_results:
                logger.warning("No results for %s, skipping", ckpt_name)
                continue
            metrics = aggregate_metrics(all_results, args.topk)
            save_result_like_training(out_json, ckpt_path, ckpt_name, all_results, metrics)

            elapsed = time.time() - t0
            logger.info(
                "[%s] done in %.1fs (%d samples) -> top1_iou=%.4f  best_iou@%d=%.4f  hit@%d=%.4f",
                ckpt_name, elapsed, len(all_results),
                metrics["top1_iou_mean"],
                args.topk, metrics[f"best_iou_in_top{args.topk}_mean"],
                args.topk, metrics[f"hit_at_{args.topk}"],
            )

        if distributed:
            dist.barrier()

    if is_main():
        logger.info("All done. Run summarize_eval.py to aggregate into CSV:")
        logger.info(
            "  python script/summarize_eval.py %s --csv test_results.csv",
            out_dir,
        )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
