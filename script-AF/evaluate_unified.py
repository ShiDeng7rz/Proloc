#!/usr/bin/env python3
"""Unified per-sample evaluation across baselines and our methods on the raw
(un-padded) benchmark.

Why this script exists:
  * Baselines (ESM-2 / ProtBert / ProtT5 / ProtCLIP / ProtST / ProTREK) write
    per_sample records with top-K window predictions (start, end, similarity)
    when their existing eval pipelines are run. Those predictions are
    independent of the ground-truth labels — they're just sliding-window
    scores against the text query — so the same top-K can be re-scored
    against a different GT (raw vs padded) without re-running inference.
  * Our models (TexPat-AF variants) emit Path 1 (residue-classifier +
    connected component) and / or Path 2 (Anchor-Free detection head) top-K
    spans. We can dump the same format with ``--save_per_sample``.

This script:
  1. Loads the raw benchmark (final_explicit_raw/<split>.jsonl.gz) and builds
     a (protein_id, interpro_id) → list of raw-GT entries lookup.
  2. Loads a method's per_sample JSON and, for each sample, joins to the raw
     GT (matching by protein_id + interpro_id, disambiguating multi-instance
     proteins by midpoint distance to the existing padded GT midpoint).
  3. Computes a unified metric set on the (raw_gt, topk_preds) pairs:
       Recall@1, Precision@1, F1@1, IoU@1, Boundary MAE@1,
       Hit@±2 @1, Hit@±2 @10, Hit@±5 @1, IoU best@10.
  4. Aggregates per kind (domain / site) and overall.
  5. Computes multi-GT metrics for the visible-multi subset (~23% of site
     records share a (protein, interpro) key with a sibling at a non-
     overlapping span). These metrics evaluate whether top-k predictions
     collectively cover ALL annotated patches, not just the canonical one.
       multi_site_recall@k    fraction of GT spans hit by any top-k pred
       multi_site_all_hit@k   1 iff ALL GT spans hit at IoU >= threshold
       multi_site_mean_iou@k  mean (over GT spans) of best top-k IoU
  6. Writes JSON output. Optionally combines multiple methods into a single
     comparison CSV when ``--aggregate`` is passed.

All metric definitions are intentionally agnostic to the decoder family. The
only adapter logic is in load_baseline_per_sample vs load_ours_per_sample.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------


@dataclass
class GTEntry:
    sample_id: str
    protein_id: str
    interpro_id: str
    kind: str
    seq_len: int
    gt_start: int
    gt_end: int
    padded_gt_start: int | None = None
    padded_gt_end: int | None = None


@dataclass
class Prediction:
    sample_id: str
    protein_id: str
    interpro_id: str
    kind: str
    seq_len: int
    gt_start: int
    gt_end: int
    # list of (start, end, score) tuples, already sorted by score desc.
    topk: list[tuple[int, int, float]] = field(default_factory=list)


# --------------------------------------------------------------------------
# Raw benchmark loader
# --------------------------------------------------------------------------


def load_raw_benchmark(raw_jsonl_gz: Path) -> dict[tuple[str, str], list[GTEntry]]:
    """(protein_id, interpro_id) -> list of GTEntry (raw GT, multi-instance possible)."""

    lookup: dict[tuple[str, str], list[GTEntry]] = defaultdict(list)
    n = 0
    with gzip.open(raw_jsonl_gz, "rt") as fin:
        for line in fin:
            rec = json.loads(line)
            entry = GTEntry(
                sample_id=rec["sample_id"],
                protein_id=rec["protein_id"],
                interpro_id=rec["interpro_id"],
                kind=rec.get("kind", ""),
                seq_len=int(rec.get("sequence_length", len(rec.get("full_sequence", "")))),
                gt_start=int(rec["start"]),
                gt_end=int(rec["end"]),
            )
            lookup[(entry.protein_id, entry.interpro_id)].append(entry)
            n += 1
    print(f"  loaded {n:,} raw benchmark samples, {len(lookup):,} (pid, iid) keys", flush=True)
    return lookup


# --------------------------------------------------------------------------
# Per-sample adapters
# --------------------------------------------------------------------------


def _match_raw_gt(
    raw_entries: list[GTEntry],
    padded_gt_start: int,
    padded_gt_end: int,
) -> GTEntry | None:
    """Pick the raw GT entry whose midpoint is closest to the padded GT midpoint.

    Disambiguates multi-instance annotations (e.g. repeat-domain proteins where
    the same InterPro id appears at multiple positions).
    """

    if not raw_entries:
        return None
    padded_mid = (padded_gt_start + padded_gt_end) / 2.0
    return min(raw_entries, key=lambda g: abs((g.gt_start + g.gt_end) / 2.0 - padded_mid))


def adapt_baseline_per_sample(
    per_sample: list[dict],
    raw_gt_lookup: dict[tuple[str, str], list[GTEntry]],
    top_k: int = 10,
) -> tuple[list[Prediction], dict[str, int]]:
    """Convert baseline sliding-window per_sample to unified Predictions.

    Expected per_sample schema (from existing scratch/region_contrast_*/
    test_eval_results/<ckpt>.json):
        {
          'protein_id', 'kind', 'interpro_id', 'function_text', 'seq_len',
          'gt_start' (padded), 'gt_end' (padded), 'gt_len',
          'top1_iou', 'best_iou_in_topk', 'hit_at_k',
          'topk': [
              {'start', 'end', 'window_size', 'similarity', 'iou', ...},
              ...
          ]
        }
    """

    out: list[Prediction] = []
    stats = {"matched": 0, "unmatched": 0, "no_topk": 0}

    for sample in per_sample:
        pid = sample["protein_id"]
        iid = sample["interpro_id"]
        padded_gt_start = int(sample["gt_start"])
        padded_gt_end = int(sample["gt_end"])

        raw_entries = raw_gt_lookup.get((pid, iid), [])
        gt = _match_raw_gt(raw_entries, padded_gt_start, padded_gt_end)
        if gt is None:
            stats["unmatched"] += 1
            continue

        topk_raw = sample.get("topk", []) or []
        if not topk_raw:
            stats["no_topk"] += 1
            continue

        topk = []
        for entry in topk_raw[:top_k]:
            topk.append((
                int(entry["start"]),
                int(entry["end"]),
                float(entry.get("similarity", entry.get("score", 0.0))),
            ))

        out.append(Prediction(
            sample_id=gt.sample_id,
            protein_id=pid,
            interpro_id=iid,
            kind=gt.kind,
            seq_len=gt.seq_len,
            gt_start=gt.gt_start,
            gt_end=gt.gt_end,
            topk=topk,
        ))
        stats["matched"] += 1

    return out, stats


def adapt_ours_per_sample(
    per_sample: list[dict],
    raw_gt_lookup: dict[tuple[str, str], list[GTEntry]],
    top_k: int = 10,
    use_af: bool = False,
) -> tuple[list[Prediction], dict[str, int]]:
    """Convert our per_sample to unified Predictions.

    Expected schema (from --save_per_sample on test_full_af.py):
        {
          'sample_id', 'protein_id', 'interpro_id', 'kind', 'site_type',
          'sequence_length',
          'gold_span': [start, end],
          'predicted_span': [start, end],   # Path 1 top-1
          'top1_iou', ...,
          'topk_spans': [[start, end, score], ...]  # Path 1 top-K (connected components)
          'af_topk_spans': [[start, end, score], ...]  # Path 2 top-K (anchor-free)
        }

    Set ``use_af=True`` to read Path 2 (AF head) instead of Path 1.
    Field names differ slightly across versions; we try common keys.
    """

    out: list[Prediction] = []
    stats = {"matched": 0, "unmatched": 0, "no_topk": 0}
    topk_field_priority = (
        ("af_topk_spans", "af_topk", "topk_af")
        if use_af
        else ("topk_spans", "topk", "predicted_topk_spans")
    )

    for sample in per_sample:
        pid = sample["protein_id"]
        iid = sample["interpro_id"]
        sample_id = sample.get("sample_id", f"{pid}::{iid}")

        # Try to match by sample_id first (if benchmark has same id), else by
        # (protein_id, interpro_id) + midpoint of stored gold_span.
        raw_entries = raw_gt_lookup.get((pid, iid), [])
        if not raw_entries:
            stats["unmatched"] += 1
            continue

        # Use the per_sample stored gold_span (padded) midpoint to disambiguate.
        gs = sample.get("gold_span") or [sample.get("gt_start"), sample.get("gt_end")]
        if isinstance(gs, list) and len(gs) >= 2 and gs[0] is not None:
            padded_gt_start = int(gs[0])
            padded_gt_end = int(gs[1])
        else:
            stats["unmatched"] += 1
            continue
        gt = _match_raw_gt(raw_entries, padded_gt_start, padded_gt_end)
        if gt is None:
            stats["unmatched"] += 1
            continue

        topk_raw = None
        for k in topk_field_priority:
            if k in sample and sample[k]:
                topk_raw = sample[k]
                break
        if not topk_raw:
            stats["no_topk"] += 1
            continue

        topk = []
        for entry in topk_raw[:top_k]:
            if isinstance(entry, (list, tuple)):
                s, e = int(entry[0]), int(entry[1])
                score = float(entry[2]) if len(entry) > 2 else 0.0
            else:
                s = int(entry["start"])
                e = int(entry["end"])
                score = float(entry.get("score", entry.get("similarity", 0.0)))
            topk.append((s, e, score))

        out.append(Prediction(
            sample_id=sample_id,
            protein_id=pid,
            interpro_id=iid,
            kind=gt.kind,
            seq_len=gt.seq_len,
            gt_start=gt.gt_start,
            gt_end=gt.gt_end,
            topk=topk,
        ))
        stats["matched"] += 1

    return out, stats


# --------------------------------------------------------------------------
# Metric primitives — decoder-agnostic
# --------------------------------------------------------------------------


def _span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Inclusive-coords IoU."""

    inter = max(0, min(a_end, b_end) - max(a_start, b_start) + 1)
    if inter == 0:
        return 0.0
    a_len = a_end - a_start + 1
    b_len = b_end - b_start + 1
    union = a_len + b_len - inter
    return inter / union


def _span_recall(pred_s: int, pred_e: int, gt_s: int, gt_e: int) -> float:
    """How much of GT is covered by the prediction."""

    inter = max(0, min(pred_e, gt_e) - max(pred_s, gt_s) + 1)
    gt_len = gt_e - gt_s + 1
    return inter / max(gt_len, 1)


def _span_precision(pred_s: int, pred_e: int, gt_s: int, gt_e: int) -> float:
    """How much of the prediction lies inside GT."""

    inter = max(0, min(pred_e, gt_e) - max(pred_s, gt_s) + 1)
    pred_len = pred_e - pred_s + 1
    return inter / max(pred_len, 1)


def _span_f1(precision: float, recall: float) -> float:
    if precision + recall <= 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _boundary_mae(pred_s: int, pred_e: int, gt_s: int, gt_e: int) -> float:
    """Total endpoint absolute error (start + end), in residues."""

    return float(abs(pred_s - gt_s) + abs(pred_e - gt_e))


def _hit_at_n(pred_s: int, pred_e: int, gt_s: int, gt_e: int, n: int) -> bool:
    """Both endpoints within ±n residues of GT."""

    return abs(pred_s - gt_s) <= n and abs(pred_e - gt_e) <= n


# --------------------------------------------------------------------------
# Per-sample / per-subset aggregation
# --------------------------------------------------------------------------


def _safe_mean(xs: list[float]) -> float:
    if not xs:
        return 0.0
    return float(sum(xs) / len(xs))


def _aggregate_subset(samples: list[Prediction]) -> dict[str, float]:
    """Compute metrics over a list of predictions."""

    metrics: dict[str, list[float]] = defaultdict(list)

    for s in samples:
        if not s.topk:
            # Treat as 'no prediction' — all metrics at worst-case.
            metrics["recall@1"].append(0.0)
            metrics["precision@1"].append(0.0)
            metrics["f1@1"].append(0.0)
            metrics["iou@1"].append(0.0)
            metrics["boundary_mae@1"].append(float(s.seq_len))
            metrics["hit_at_pm2@1"].append(0.0)
            metrics["hit_at_pm5@1"].append(0.0)
            metrics["iou_best@10"].append(0.0)
            metrics["hit_at_pm2@10"].append(0.0)
            metrics["hit_at_pm5@10"].append(0.0)
            continue

        # Top-1 metrics
        ps, pe, _ = s.topk[0]
        recall_1 = _span_recall(ps, pe, s.gt_start, s.gt_end)
        prec_1 = _span_precision(ps, pe, s.gt_start, s.gt_end)
        iou_1 = _span_iou(ps, pe, s.gt_start, s.gt_end)
        f1_1 = _span_f1(prec_1, recall_1)
        bmae_1 = _boundary_mae(ps, pe, s.gt_start, s.gt_end)
        hit2_1 = _hit_at_n(ps, pe, s.gt_start, s.gt_end, 2)
        hit5_1 = _hit_at_n(ps, pe, s.gt_start, s.gt_end, 5)

        metrics["recall@1"].append(recall_1)
        metrics["precision@1"].append(prec_1)
        metrics["f1@1"].append(f1_1)
        metrics["iou@1"].append(iou_1)
        metrics["boundary_mae@1"].append(bmae_1)
        metrics["hit_at_pm2@1"].append(1.0 if hit2_1 else 0.0)
        metrics["hit_at_pm5@1"].append(1.0 if hit5_1 else 0.0)

        # Top-K (k=10) metrics
        topk_iou = [
            _span_iou(p_s, p_e, s.gt_start, s.gt_end)
            for p_s, p_e, _ in s.topk[:10]
        ]
        metrics["iou_best@10"].append(max(topk_iou) if topk_iou else 0.0)
        metrics["hit_at_pm2@10"].append(
            1.0 if any(_hit_at_n(p_s, p_e, s.gt_start, s.gt_end, 2)
                       for p_s, p_e, _ in s.topk[:10]) else 0.0,
        )
        metrics["hit_at_pm5@10"].append(
            1.0 if any(_hit_at_n(p_s, p_e, s.gt_start, s.gt_end, 5)
                       for p_s, p_e, _ in s.topk[:10]) else 0.0,
        )

    out = {f"n_samples": float(len(samples))}
    for k, vs in metrics.items():
        out[k] = _safe_mean(vs)
    return out


def aggregate(predictions: list[Prediction]) -> dict[str, dict[str, float]]:
    """Group predictions by kind and compute metrics per subset + overall."""

    by_kind: dict[str, list[Prediction]] = defaultdict(list)
    for p in predictions:
        by_kind[p.kind or "unknown"].append(p)

    out = {"overall": _aggregate_subset(predictions)}
    for kind, samples in by_kind.items():
        out[kind] = _aggregate_subset(samples)
    return out


# --------------------------------------------------------------------------
# Multi-GT metrics — for the visible multi-instance subset
# --------------------------------------------------------------------------


@dataclass
class MultiGTGroup:
    """A (protein_id, interpro_id) group with all annotated GT spans.

    Multiple ``Prediction`` records sharing the same (pid, iid) are merged
    into one group: their top-k predictions are deduplicated (they share the
    same input, so the model outputs are identical), and their ``gt_*`` fields
    are collected into ``gt_spans``.
    """

    protein_id: str
    interpro_id: str
    kind: str
    seq_len: int
    gt_spans: list[tuple[int, int]] = field(default_factory=list)
    topk: list[tuple[int, int, float]] = field(default_factory=list)


def build_multi_gt_groups(predictions: list[Prediction]) -> list[MultiGTGroup]:
    """Merge predictions sharing (protein_id, interpro_id) into multi-GT groups.

    The top-k predictions are taken from the first record of each group; in
    principle all records with the same (pid, iid) share identical model
    outputs (same input -> same forward), but if they differ (e.g. cached
    baselines with stochasticity), we take the first deterministically.
    """

    by_key: dict[tuple[str, str], list[Prediction]] = defaultdict(list)
    for p in predictions:
        by_key[(p.protein_id, p.interpro_id)].append(p)

    groups: list[MultiGTGroup] = []
    for (pid, iid), preds in by_key.items():
        spans = sorted({(p.gt_start, p.gt_end) for p in preds})
        groups.append(MultiGTGroup(
            protein_id=pid,
            interpro_id=iid,
            kind=preds[0].kind,
            seq_len=preds[0].seq_len,
            gt_spans=spans,
            topk=preds[0].topk,
        ))
    return groups


def _multi_gt_metrics_for_group(
    group: MultiGTGroup,
    top_k: int,
    iou_thresholds: tuple[float, ...],
) -> dict[str, float]:
    """Compute multi-GT metrics for one group at multiple IoU thresholds."""

    out: dict[str, float] = {"n_gt_spans": float(len(group.gt_spans))}

    if not group.gt_spans or not group.topk:
        for thr in iou_thresholds:
            tag = f"{int(thr*100)}"
            out[f"multi_site_recall@{top_k}_iou{tag}"] = 0.0
            out[f"multi_site_all_hit@{top_k}_iou{tag}"] = 0.0
        out[f"multi_site_mean_iou@{top_k}"] = 0.0
        return out

    topk_preds = group.topk[:top_k]

    # Best IoU between each GT span and any top-k pred
    best_iou_per_gt = []
    for gs, ge in group.gt_spans:
        best_iou = max(
            (_span_iou(ps, pe, gs, ge) for ps, pe, _ in topk_preds),
            default=0.0,
        )
        best_iou_per_gt.append(best_iou)

    out[f"multi_site_mean_iou@{top_k}"] = float(
        sum(best_iou_per_gt) / len(best_iou_per_gt)
    )

    for thr in iou_thresholds:
        tag = f"{int(thr*100)}"
        hits = [1.0 if v >= thr else 0.0 for v in best_iou_per_gt]
        out[f"multi_site_recall@{top_k}_iou{tag}"] = float(sum(hits) / len(hits))
        out[f"multi_site_all_hit@{top_k}_iou{tag}"] = (
            1.0 if all(h > 0 for h in hits) else 0.0
        )
    return out


def _aggregate_multi_gt_subset(
    groups: list[MultiGTGroup],
    top_k: int,
    iou_thresholds: tuple[float, ...],
) -> dict[str, float]:
    """Compute multi-GT metrics over a list of groups."""

    accum: dict[str, list[float]] = defaultdict(list)
    for g in groups:
        gm = _multi_gt_metrics_for_group(g, top_k=top_k, iou_thresholds=iou_thresholds)
        for k, v in gm.items():
            accum[k].append(v)

    out: dict[str, float] = {
        "n_groups": float(len(groups)),
        "n_groups_multi": float(sum(1 for g in groups if len(g.gt_spans) >= 2)),
    }
    for k, vs in accum.items():
        out[k] = _safe_mean(vs)
    return out


def aggregate_multi_gt(
    predictions: list[Prediction],
    top_k: int = 10,
    iou_thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict[str, dict[str, float]]:
    """Multi-GT aggregation per kind + overall + visible-multi subset.

    Returns a dict with subset keys:
      'overall', 'site', 'domain', 'visible_multi', 'visible_multi_site',
      'visible_multi_domain'.
    The ``visible_multi*`` subsets contain only groups with >=2 GT spans, on
    which the multi-detection ability of top-k decoders can be fairly tested.
    """

    groups = build_multi_gt_groups(predictions)
    by_kind: dict[str, list[MultiGTGroup]] = defaultdict(list)
    for g in groups:
        by_kind[g.kind or "unknown"].append(g)

    out: dict[str, dict[str, float]] = {
        "overall": _aggregate_multi_gt_subset(groups, top_k, iou_thresholds),
    }
    for kind, gs in by_kind.items():
        out[kind] = _aggregate_multi_gt_subset(gs, top_k, iou_thresholds)

    visible_multi = [g for g in groups if len(g.gt_spans) >= 2]
    out["visible_multi"] = _aggregate_multi_gt_subset(
        visible_multi, top_k, iou_thresholds,
    )
    for kind in ("site", "domain"):
        kind_groups = [g for g in visible_multi if g.kind == kind]
        out[f"visible_multi_{kind}"] = _aggregate_multi_gt_subset(
            kind_groups, top_k, iou_thresholds,
        )
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def cmd_eval_one(args: argparse.Namespace) -> None:
    print(f"Loading raw benchmark: {args.raw_benchmark}", flush=True)
    raw_lookup = load_raw_benchmark(Path(args.raw_benchmark))

    print(f"Loading method per_sample: {args.per_sample}", flush=True)
    with open(args.per_sample) as f:
        data = json.load(f)
    per_sample = data.get("per_sample") if isinstance(data, dict) else data
    if per_sample is None:
        sys.exit(f"ERROR: no 'per_sample' field in {args.per_sample}")
    print(f"  {len(per_sample):,} per_sample records", flush=True)

    if args.method_type == "baseline-sw":
        preds, stats = adapt_baseline_per_sample(per_sample, raw_lookup, top_k=args.top_k)
    elif args.method_type == "ours-path1":
        preds, stats = adapt_ours_per_sample(
            per_sample, raw_lookup, top_k=args.top_k, use_af=False,
        )
    elif args.method_type == "ours-af":
        preds, stats = adapt_ours_per_sample(
            per_sample, raw_lookup, top_k=args.top_k, use_af=True,
        )
    else:
        sys.exit(f"Unknown --method-type: {args.method_type}")

    print(
        f"  matched={stats['matched']:,}  unmatched={stats['unmatched']:,}  "
        f"no_topk={stats['no_topk']:,}",
        flush=True,
    )

    print("Computing metrics ...", flush=True)
    metrics = aggregate(preds)
    multi_gt_metrics = aggregate_multi_gt(
        preds, top_k=args.top_k, iou_thresholds=(0.3, 0.5, 0.7),
    )

    out = {
        "method": args.method_name,
        "method_type": args.method_type,
        "per_sample_path": args.per_sample,
        "raw_benchmark_path": args.raw_benchmark,
        "match_stats": stats,
        "metrics": metrics,
        "multi_gt_metrics": multi_gt_metrics,
    }

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {args.output}", flush=True)

    _print_table(args.method_name, metrics)
    _print_multi_gt_table(args.method_name, multi_gt_metrics, top_k=args.top_k)


def _print_table(method_name: str, metrics: dict[str, dict[str, float]]) -> None:
    print()
    print(f"=== {method_name} ===")
    cols = [
        "n_samples",
        "iou@1", "recall@1", "precision@1", "f1@1",
        "boundary_mae@1", "hit_at_pm2@1", "hit_at_pm5@1",
        "iou_best@10", "hit_at_pm2@10", "hit_at_pm5@10",
    ]
    header = f"{'subset':<10} " + "  ".join(f"{c:<16}" for c in cols)
    print(header)
    print("-" * len(header))
    for subset in ("overall", "domain", "site"):
        if subset not in metrics:
            continue
        row = [f"{subset:<10}"]
        for c in cols:
            v = metrics[subset].get(c, 0.0)
            if c == "n_samples":
                row.append(f"{int(v):<16,}")
            else:
                row.append(f"{v:<16.4f}")
        print("  ".join(row))


def _print_multi_gt_table(
    method_name: str,
    metrics: dict[str, dict[str, float]],
    top_k: int,
) -> None:
    print()
    print(f"=== {method_name}  (multi-GT) ===")
    cols = [
        "n_groups", "n_groups_multi",
        f"multi_site_recall@{top_k}_iou30",
        f"multi_site_recall@{top_k}_iou50",
        f"multi_site_recall@{top_k}_iou70",
        f"multi_site_all_hit@{top_k}_iou30",
        f"multi_site_all_hit@{top_k}_iou50",
        f"multi_site_mean_iou@{top_k}",
    ]
    short = {
        "n_groups": "n_grp",
        "n_groups_multi": "n_grp>=2",
        f"multi_site_recall@{top_k}_iou30": f"recall@{top_k}_30",
        f"multi_site_recall@{top_k}_iou50": f"recall@{top_k}_50",
        f"multi_site_recall@{top_k}_iou70": f"recall@{top_k}_70",
        f"multi_site_all_hit@{top_k}_iou30": f"all_hit@{top_k}_30",
        f"multi_site_all_hit@{top_k}_iou50": f"all_hit@{top_k}_50",
        f"multi_site_mean_iou@{top_k}": f"mean_iou@{top_k}",
    }
    header = f"{'subset':<22} " + "  ".join(f"{short[c]:<14}" for c in cols)
    print(header)
    print("-" * len(header))
    for subset in (
        "overall", "site", "domain",
        "visible_multi", "visible_multi_site", "visible_multi_domain",
    ):
        if subset not in metrics:
            continue
        row = [f"{subset:<22}"]
        for c in cols:
            v = metrics[subset].get(c, 0.0)
            if c.startswith("n_"):
                row.append(f"{int(v):<14,}")
            else:
                row.append(f"{v:<14.4f}")
        print("  ".join(row))


def cmd_aggregate(args: argparse.Namespace) -> None:
    """Combine multiple per-method JSON outputs into a single comparison CSV.

    Writes one CSV with single-GT metrics (per subset = overall/site/domain)
    and a second CSV (suffix ``.multi_gt.csv``) with multi-GT metrics
    (per subset = overall/site/domain/visible_multi/visible_multi_site/
    visible_multi_domain).
    """

    rows: list[dict[str, object]] = []
    cols = [
        "iou@1", "recall@1", "precision@1", "f1@1",
        "boundary_mae@1", "hit_at_pm2@1", "hit_at_pm5@1",
        "iou_best@10", "hit_at_pm2@10", "hit_at_pm5@10",
    ]
    multi_rows: list[dict[str, object]] = []
    multi_cols: list[str] = []

    for path in args.inputs:
        d = json.load(open(path))
        method = d["method"]
        for subset, mvals in d["metrics"].items():
            row = {"method": method, "subset": subset, "n_samples": int(mvals.get("n_samples", 0))}
            for c in cols:
                row[c] = mvals.get(c, 0.0)
            rows.append(row)

        for subset, mvals in d.get("multi_gt_metrics", {}).items():
            if not multi_cols:
                multi_cols = [k for k in mvals if k not in ("n_groups", "n_groups_multi")]
            row = {
                "method": method,
                "subset": subset,
                "n_groups": int(mvals.get("n_groups", 0)),
                "n_groups_multi": int(mvals.get("n_groups_multi", 0)),
            }
            for c in multi_cols:
                row[c] = mvals.get(c, 0.0)
            multi_rows.append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "subset", "n_samples", *cols])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Wrote {out_path}  ({len(rows)} rows)", flush=True)

    if multi_rows:
        multi_path = out_path.with_suffix(".multi_gt.csv")
        with open(multi_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["method", "subset", "n_groups", "n_groups_multi", *multi_cols],
            )
            writer.writeheader()
            for r in multi_rows:
                writer.writerow(r)
        print(f"Wrote {multi_path}  ({len(multi_rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate one method on raw benchmark.")
    p_eval.add_argument("--raw-benchmark", required=True,
                        help="Path to final_explicit_raw/<split>.jsonl.gz")
    p_eval.add_argument("--per-sample", required=True,
                        help="Method's per_sample JSON path.")
    p_eval.add_argument("--method-type", required=True,
                        choices=["baseline-sw", "ours-path1", "ours-af"])
    p_eval.add_argument("--method-name", required=True,
                        help="Short name for this method (used in output).")
    p_eval.add_argument("--top-k", type=int, default=10)
    p_eval.add_argument("--output",
                        help="Where to write the per-method metric JSON.")
    p_eval.set_defaults(func=cmd_eval_one)

    p_agg = sub.add_parser("aggregate",
                            help="Combine multiple per-method JSON outputs into a CSV.")
    p_agg.add_argument("--inputs", nargs="+", required=True,
                        help="Paths to per-method JSONs produced by 'eval'.")
    p_agg.add_argument("--output", required=True, help="Comparison CSV path.")
    p_agg.set_defaults(func=cmd_aggregate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
