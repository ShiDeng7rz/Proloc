#!/usr/bin/env python3
"""Distributed full-test evaluation for TexPat-AF (residue_classify_esm2_protst_attn_af).

Mirrors residue_classify_esm2_protst_attn/test_full.py but uses
``build_model_attn_af`` so it handles TexPatAFModel checkpoints that contain
optional AdaLN-zero and Anchor-Free aux head modules. Forward returns a
3-tuple ``(logit, num_residues, af_output)`` so we additionally compute the
Anchor-Free / sliding-window metric block in the output JSON.

Backward-compatible with non-AF ckpts: if the ckpt's config has
``use_adaln_zero=False`` and ``use_anchor_free=False`` the model degrades to
the baseline attn architecture and the af/sw metric block is omitted.

Usage:
    bash residue_classify_esm2_protst_attn_af/test_full_af.sh
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
_PROTST_ATTN_DIR = os.path.join(_REPO_ROOT, "residue_classify_esm2_protst_attn")
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, _PROTST_ATTN_DIR)  # provides ResidueTestDataset / collate_test_batch
sys.path.insert(0, os.path.join(_REPO_ROOT, "script-AF"))

from torchdrug import core  # noqa: E402, F401
from protst import data as protst_data  # noqa: E402, F401
from protst import model as protst_model  # noqa: E402, F401  -- registers PretrainESM

from script.run_region_contrast import load_config  # noqa: E402

# Build TexPatAFModel and friends via the training entry point's builder.
# Importing run_residue_classify_attn_af side-effect-loads anchor_free_components
# into sys.modules; we re-use *that* module instance below so the
# AnchorFreeSamplePrediction dataclass identity is the same one the builder
# produces (otherwise pickle for dist.gather_object will reject it as a
# "different class with same name").
import run_residue_classify_attn_af as _rraa  # noqa: E402
build_model_attn_af = _rraa.build_model_attn_af
afc = _rraa.afc

# Use the existing ProtST test dataset / collator and metric helpers.
from test_one import ResidueTestDataset, collate_test_batch  # noqa: E402

# metrics.py is colocated under residue_classify_esm2_protst_attn so the import
# resolves through ``sys.path.insert(0, _PROTST_ATTN_DIR)`` above.
from metrics import (  # noqa: E402
    build_sample_prediction,
    compute_binary_auroc,
    compute_binary_f1,
)


logger = logging.getLogger(__name__)


# ============================== Args + DDP ==================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--test_file", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--smoothing", type=int, default=9)
    p.add_argument("--save_per_sample", action="store_true")
    return p.parse_args()


def setup_distributed():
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


# ============================== Aggregation =================================

_SAMPLE_FIELDS = (
    "sample_id", "protein_id", "interpro_id", "kind", "site_type",
    "sequence_length", "gold_span", "predicted_span", "topk_spans",
    "top1_iou", "hit_at_1", "hit_at_k", "hit_at_k_overlap",
    "hit_at_k_iou_0_7", "best_iou_at_k", "topk_avg_iou",
    "positive_mean_score", "background_mean_score",
)


def sample_to_dict(sp) -> dict:
    return {f: getattr(sp, f) for f in _SAMPLE_FIELDS}


def _mean(records, field, default=0.0):
    if not records:
        return default
    return sum(r[field] for r in records) / len(records)


def aggregate_inspan_metrics(per_sample, flat_logits, flat_targets,
                             threshold=0.5):
    flat_probs = torch.sigmoid(flat_logits)
    residue_auroc = compute_binary_auroc(flat_probs, flat_targets)
    residue_f1 = compute_binary_f1(flat_probs, flat_targets, threshold=threshold)

    pos_mean = _mean(per_sample, "positive_mean_score")
    bg_mean = _mean(per_sample, "background_mean_score")

    out = {
        "n_samples": len(per_sample),
        "n_residues": int(flat_logits.numel()),
        "n_positive_residues": int((flat_targets == 1).sum().item()),
        "patch_iou": _mean(per_sample, "top1_iou"),
        "hit_at_1": _mean(per_sample, "hit_at_1"),
        "hit_at_k": _mean(per_sample, "hit_at_k"),
        "best_iou_at_k": _mean(per_sample, "best_iou_at_k"),
        "hit_at_k_overlap": _mean(per_sample, "hit_at_k_overlap"),
        "hit_at_k_iou_0_7": _mean(per_sample, "hit_at_k_iou_0_7"),
        "topk_avg_iou": _mean(per_sample, "topk_avg_iou"),
        "positive_mean_score": pos_mean,
        "background_mean_score": bg_mean,
        "score_gap": pos_mean - bg_mean,
        "residue_auroc": residue_auroc,
        "residue_f1": residue_f1,
    }

    by_kind = defaultdict(list)
    for r in per_sample:
        by_kind[r.get("kind", "")].append(r)
    for kind, recs in by_kind.items():
        if not kind:
            continue
        prefix = f"{kind}_"
        out[f"{prefix}n_samples"] = len(recs)
        out[f"{prefix}patch_iou"] = _mean(recs, "top1_iou")
        out[f"{prefix}hit_at_1"] = _mean(recs, "hit_at_1")
        out[f"{prefix}hit_at_k"] = _mean(recs, "hit_at_k")
        out[f"{prefix}best_iou_at_k"] = _mean(recs, "best_iou_at_k")
        out[f"{prefix}hit_at_k_iou_0_7"] = _mean(recs, "hit_at_k_iou_0_7")
    return out


def _af_decode_kwargs_from_cfg(cfg):
    head_cfg = cfg.get("head", {}) or {}
    return {
        "length_method": head_cfg.get("af_decode_method", "both"),
        "top_k": int(head_cfg.get("af_top_k", 10)),
        "nms_iou_threshold": float(head_cfg.get("af_nms_iou", 0.5)),
        "start_threshold": float(head_cfg.get("af_start_threshold", 0.3)),
        "end_threshold": float(head_cfg.get("af_end_threshold", 0.3)),
        "max_start_positions": int(head_cfg.get("af_max_start_positions", 32)),
        "max_end_positions_per_start": int(head_cfg.get("af_max_end_positions_per_start", 8)),
        "min_span_length": int(head_cfg.get("af_min_span_length", 5)),
        "max_span_length": int(head_cfg.get("af_max_span_length", 500)),
    }


# ============================== Main ========================================

def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [rank %(name)s] %(levelname)s %(message)s")

    local_rank, rank, world_size, distributed = setup_distributed()
    if not is_main():
        logging.getLogger().setLevel(logging.WARNING)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")
    device = torch.device(f"cuda:{local_rank}")

    cfg = load_config(args.config)
    # Skip the slow ProtST overlay load: the ckpt has the full state dict.
    cfg["protst_checkpoint"] = None
    # Same for raw_text_model_path: the ckpt carries text_encoder weights.
    cfg["raw_text_model_path"] = None
    # build_model_attn_af refuses to construct AF/AdaLN without
    # init_checkpoint; we override below with --ckpt, but the validator runs
    # at build time. Provide a placeholder that points at --ckpt itself so it
    # passes the existence check; we'll re-load --ckpt explicitly afterwards.
    cfg["train"] = dict(cfg.get("train", {}) or {})
    cfg["train"]["init_checkpoint"] = args.ckpt

    if is_main():
        logger.info("Distributed: %s, world_size=%d", distributed, world_size)
        logger.info("Device: %s", device)
        logger.info("Ckpt: %s", args.ckpt)
        logger.info("Test file: %s", args.test_file)
        logger.info("Output: %s", args.output)
        logger.info("Decode: top_k=%d, threshold=%.2f, smoothing=%d",
                    args.top_k, args.threshold, args.smoothing)

    # --- Build model (build_model_attn_af already warm-starts from --ckpt
    #     since we set train.init_checkpoint above). ---
    model = build_model_attn_af(cfg, device)
    head_cfg = cfg.get("head", {}) or {}
    use_af = bool(head_cfg.get("use_anchor_free", False))
    sw_window_sizes = tuple(
        int(size) for size in head_cfg.get("af_sw_window_sizes", (15, 31, 63, 127, 255))
    )
    model.eval()

    # --- Load + shard test data ---
    tokenizer = model.text_encoder.tokenizer
    full_ds = ResidueTestDataset(
        args.test_file,
        max_seq_len=cfg.data.get("max_seq_len", 1022),
        text_tokenizer=tokenizer,
        max_text_length=cfg.data.get("max_text_length", 128),
        max_samples=args.max_samples,
        seed=args.seed,
    )
    indices = list(range(rank, len(full_ds), world_size))
    my_ds = Subset(full_ds, indices)
    if is_main():
        logger.info("Test set: %d samples (global), ~%d per rank",
                    len(full_ds), len(my_ds))

    loader = DataLoader(
        my_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_test_batch,
        pin_memory=True,
    )

    af_decode_kwargs = _af_decode_kwargs_from_cfg(cfg)

    # --- Forward + per-sample decode ---
    sample_dicts_local: list[dict] = []
    flat_logits_chunks: list[torch.Tensor] = []
    flat_targets_chunks: list[torch.Tensor] = []
    af_predictions_local: list = []
    sw_inputs_local: list[dict] = []

    t0 = time.time()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"r{rank}", ncols=120,
                          disable=not is_main()):
            graph = batch["graph"].to(device)
            text_ids = batch["text_ids"].to(device)
            forward_out = model(graph=graph, text_ids=text_ids)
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
                valid_mask = torch.ones(n, dtype=torch.bool, device=device)
                gold_start = int(meta["start"])
                gold_end = int(meta["end"])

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
                    top_k=args.top_k,
                    threshold=args.threshold,
                    smoothing_kernel_size=args.smoothing,
                )
                sp_dict = sample_to_dict(sp)
                # Attach AF top-k spans so downstream `evaluate_unified.py` in
                # ``ours-af`` mode can read AF path predictions on the same
                # per_sample records as the direct path.
                if use_af and decoded_batch is not None:
                    sp_dict["af_topk_spans"] = [
                        [int(ds.start), int(ds.end), float(ds.score)]
                        for ds in decoded_batch[i][:args.top_k]
                    ]
                sample_dicts_local.append(sp_dict)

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
                        top_k=args.top_k,
                    )
                    af_predictions_local.append(af_pred)
                    sw_inputs_local.append({
                        "in_span_probs": torch.sigmoid(sample_logits).float().cpu(),
                        "gold_span": (gold_start, gold_end),
                        "sequence_length": int(n),
                        "kind": meta["kind"],
                    })

                offset += n

    flat_logits_local = (torch.cat(flat_logits_chunks)
                         if flat_logits_chunks else torch.empty(0))
    flat_targets_local = (torch.cat(flat_targets_chunks)
                          if flat_targets_chunks else torch.empty(0))

    elapsed_local = time.time() - t0
    logger.warning("[rank %d] %d samples, %d residues, %.1fs",
                   rank, len(sample_dicts_local),
                   int(flat_logits_local.numel()), elapsed_local)

    # --- Gather to rank 0 ---
    if distributed:
        dist.barrier()
        gathered_preds = [None] * world_size if is_main() else None
        dist.gather_object(sample_dicts_local, gathered_preds, dst=0)
        gathered_logits = [None] * world_size if is_main() else None
        dist.gather_object(flat_logits_local, gathered_logits, dst=0)
        gathered_targets = [None] * world_size if is_main() else None
        dist.gather_object(flat_targets_local, gathered_targets, dst=0)
        gathered_af = [None] * world_size if is_main() else None
        dist.gather_object(af_predictions_local, gathered_af, dst=0)
        gathered_sw = [None] * world_size if is_main() else None
        dist.gather_object(sw_inputs_local, gathered_sw, dst=0)

        if is_main():
            all_sample_dicts: list[dict] = []
            for chunk in gathered_preds:
                all_sample_dicts.extend(chunk)
            all_logits = torch.cat([t for t in gathered_logits])
            all_targets = torch.cat([t for t in gathered_targets])
            all_af = []
            for chunk in gathered_af:
                all_af.extend(chunk)
            all_sw = []
            for chunk in gathered_sw:
                all_sw.extend(chunk)
        else:
            all_sample_dicts = []
            all_logits = torch.empty(0)
            all_targets = torch.empty(0)
            all_af = []
            all_sw = []
    else:
        all_sample_dicts = sample_dicts_local
        all_logits = flat_logits_local
        all_targets = flat_targets_local
        all_af = af_predictions_local
        all_sw = sw_inputs_local

    # --- Aggregate + save (rank 0) ---
    if is_main():
        metrics = aggregate_inspan_metrics(
            all_sample_dicts, all_logits, all_targets,
            threshold=args.threshold,
        )

        # Anchor-Free metrics (when use_anchor_free=true).
        if use_af and all_af:
            metrics.update(afc.summarize_anchor_free(all_af))
            metrics.update(afc.summarize_sliding_window(
                in_span_probs_per_sample=[item["in_span_probs"] for item in all_sw],
                gold_spans=[item["gold_span"] for item in all_sw],
                sequence_lengths=[item["sequence_length"] for item in all_sw],
                kinds=[item["kind"] for item in all_sw],
                window_sizes=sw_window_sizes,
                top_k=args.top_k,
            ))

        elapsed_total = time.time() - t0

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "checkpoint": args.ckpt,
            "test_file": args.test_file,
            "n_samples": len(all_sample_dicts),
            "config": {
                "top_k": args.top_k,
                "threshold": args.threshold,
                "smoothing_kernel_size": args.smoothing,
                "max_samples": args.max_samples,
                "batch_size": args.batch_size,
                "world_size": world_size,
                "max_seq_len": cfg.data.get("max_seq_len", 1022),
                "max_text_length": cfg.data.get("max_text_length", 128),
                "use_adaln_zero": bool(head_cfg.get("use_adaln_zero", False)),
                "use_anchor_free": use_af,
            },
            "metrics": metrics,
            "elapsed_seconds": elapsed_total,
        }
        if args.save_per_sample:
            body["per_sample"] = all_sample_dicts
        with open(out_path, "w") as f:
            json.dump(body, f, indent=2, ensure_ascii=False)

        logger.info("=" * 64)
        logger.info("Done in %.1fs.  Output: %s", elapsed_total, out_path)
        logger.info("=" * 64)
        headline = [
            ("patch_iou",        metrics.get("patch_iou")),
            ("hit_at_1",         metrics.get("hit_at_1")),
            ("hit_at_k",         metrics.get("hit_at_k")),
            ("residue_auroc",    metrics.get("residue_auroc")),
            ("residue_f1",       metrics.get("residue_f1")),
        ]
        for k, v in headline:
            v_str = "n/a" if v is None else f"{v:.4f}"
            logger.info("  %-22s %s", k, v_str)
        if use_af and metrics.get("af_patch_iou") is not None:
            logger.info("-" * 64)
            logger.info("  af_patch_iou           %.4f", metrics["af_patch_iou"])
            logger.info("  af_best_iou_in_top10   %.4f", metrics["af_best_iou_in_top10"])
            logger.info("  af_hit_at_10           %.4f", metrics["af_hit_at_10"])
            logger.info("  af_top10_avg_iou       %.4f", metrics["af_top10_avg_iou"])
            logger.info("  af_boundary_mae        %.4f", metrics["af_boundary_mae"])
            logger.info("  af_nonfallback_rate    %.4f", metrics["af_nonfallback_rate"])
            logger.info("  sw_top1_iou_mean       %.4f", metrics.get("sw_top1_iou_mean", float("nan")))
        logger.info("=" * 64)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
