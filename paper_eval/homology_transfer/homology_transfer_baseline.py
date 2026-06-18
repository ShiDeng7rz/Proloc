#!/usr/bin/env python3
"""Minimal MMseqs2/BLAST-style homology-transfer baseline for ProLoc.

This script intentionally implements the smallest publishable baseline:
training proteins are searched by sequence similarity, only training-set
annotations with the same InterPro identifier are eligible for transfer, and
their spans are projected onto the test protein through the pairwise alignment.
No validation or test annotations are used for prediction.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Annotation:
    sample_id: str
    protein_id: str
    interpro_id: str
    kind: str
    start: int
    end: int
    seq_len: int


@dataclass
class Candidate:
    start: int
    end: int
    score: float
    bitscore: float
    pident: float
    projection_coverage: float
    train_protein_id: str
    train_sample_id: str


def open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


def jsonl_records(path: Path) -> Iterable[dict]:
    with open_text(path) as fin:
        for line in fin:
            if line.strip():
                yield json.loads(line)


def get_sequence(rec: dict) -> str:
    for key in ("full_sequence", "sequence", "protein_sequence"):
        seq = rec.get(key)
        if seq:
            return str(seq)
    raise KeyError(f"sequence field missing in record keys={sorted(rec)}")


def get_seq_len(rec: dict, seq: str) -> int:
    for key in ("sequence_length", "protein_length", "full_length"):
        if rec.get(key) is not None:
            return int(rec[key])
    return len(seq)


def get_span(rec: dict) -> tuple[int, int]:
    """Return inclusive coordinates, matching script-AF/evaluate_unified.py."""

    if "start" in rec and "end" in rec:
        return int(rec["start"]), int(rec["end"])
    if "span_start0" in rec and "span_end0" in rec:
        # span_end0 is usually half-open in model batches.
        return int(rec["span_start0"]), int(rec["span_end0"]) - 1
    raise KeyError(f"span fields missing in record keys={sorted(rec)}")


def write_fasta(records: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fout:
        for pid, seq in sorted(records.items()):
            fout.write(f">{pid}\n")
            for i in range(0, len(seq), 80):
                fout.write(seq[i : i + 80] + "\n")


def cmd_prepare(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_seqs: dict[str, str] = {}
    test_seqs: dict[str, str] = {}
    train_ann: list[Annotation] = []
    test_ann: list[Annotation] = []

    for rec in jsonl_records(Path(args.train_jsonl)):
        pid = str(rec["protein_id"])
        iid = str(rec["interpro_id"])
        seq = get_sequence(rec)
        start, end = get_span(rec)
        train_seqs.setdefault(pid, seq)
        train_ann.append(
            Annotation(
                sample_id=str(rec.get("sample_id", f"{pid}::{iid}::{start}-{end}")),
                protein_id=pid,
                interpro_id=iid,
                kind=str(rec.get("kind", "")),
                start=start,
                end=end,
                seq_len=get_seq_len(rec, seq),
            )
        )

    for rec in jsonl_records(Path(args.test_jsonl)):
        pid = str(rec["protein_id"])
        iid = str(rec["interpro_id"])
        seq = get_sequence(rec)
        start, end = get_span(rec)
        test_seqs.setdefault(pid, seq)
        test_ann.append(
            Annotation(
                sample_id=str(rec.get("sample_id", f"{pid}::{iid}::{start}-{end}")),
                protein_id=pid,
                interpro_id=iid,
                kind=str(rec.get("kind", "")),
                start=start,
                end=end,
                seq_len=get_seq_len(rec, seq),
            )
        )

    write_fasta(train_seqs, out_dir / "train_proteins.fasta")
    write_fasta(test_seqs, out_dir / "test_proteins.fasta")

    write_annotations(train_ann, out_dir / "train_annotations.jsonl")
    write_annotations(test_ann, out_dir / "test_annotations.jsonl")

    summary = {
        "train_examples": len(train_ann),
        "test_examples": len(test_ann),
        "train_proteins": len(train_seqs),
        "test_proteins": len(test_seqs),
        "train_interpro_ids": len({a.interpro_id for a in train_ann}),
        "test_interpro_ids": len({a.interpro_id for a in test_ann}),
    }
    with open(out_dir / "prepare_summary.json", "w") as fout:
        json.dump(summary, fout, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def write_annotations(annotations: list[Annotation], path: Path) -> None:
    with open(path, "w") as fout:
        for a in annotations:
            fout.write(json.dumps(a.__dict__) + "\n")


def read_annotations(path: Path) -> list[Annotation]:
    return [Annotation(**rec) for rec in jsonl_records(path)]


def cmd_print_mmseqs_command(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    print(
        "mmseqs easy-search "
        f"{out_dir / 'test_proteins.fasta'} "
        f"{out_dir / 'train_proteins.fasta'} "
        f"{out_dir / 'mmseqs_hits.tsv'} "
        f"{out_dir / 'tmp_mmseqs'} "
        "--threads 32 -s 7.5 --max-seqs 100 "
        "--format-output query,target,pident,alnlen,qstart,qend,tstart,tend,"
        "evalue,bits,qseq,tseq"
    )


def parse_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def build_target_to_query_map(
    qseq: str,
    tseq: str,
    qstart_1: int,
    tstart_1: int,
) -> dict[int, int]:
    """Build 0-based target residue -> 0-based query residue map."""

    q_pos = qstart_1 - 1
    t_pos = tstart_1 - 1
    mapping: dict[int, int] = {}
    for q_char, t_char in zip(qseq, tseq):
        q_has = q_char != "-"
        t_has = t_char != "-"
        if q_has and t_has:
            mapping[t_pos] = q_pos
        if q_has:
            q_pos += 1
        if t_has:
            t_pos += 1
    return mapping


def project_span(
    train_start: int,
    train_end: int,
    mapping: dict[int, int],
) -> tuple[int, int, float] | None:
    mapped = [mapping[pos] for pos in range(train_start, train_end + 1) if pos in mapping]
    span_len = max(1, train_end - train_start + 1)
    if not mapped:
        return None
    return min(mapped), max(mapped), len(mapped) / span_len


def read_mmseqs_hits(path: Path) -> dict[str, list[dict]]:
    hits: dict[str, list[dict]] = defaultdict(list)
    with open(path) as fin:
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 12:
                continue
            (
                query,
                target,
                pident,
                alnlen,
                qstart,
                qend,
                tstart,
                tend,
                evalue,
                bits,
                qseq,
                tseq,
            ) = parts[:12]
            hits[query].append(
                {
                    "query": query,
                    "target": target,
                    "pident": parse_float(pident),
                    "alnlen": int(float(alnlen)),
                    "qstart": int(float(qstart)),
                    "qend": int(float(qend)),
                    "tstart": int(float(tstart)),
                    "tend": int(float(tend)),
                    "evalue": parse_float(evalue, 1.0),
                    "bits": parse_float(bits),
                    "qseq": qseq,
                    "tseq": tseq,
                }
            )
    for query in hits:
        hits[query].sort(key=lambda h: h["bits"], reverse=True)
    return hits


def cmd_project(args: argparse.Namespace) -> None:
    train_ann = read_annotations(Path(args.train_annotations))
    test_ann = read_annotations(Path(args.test_annotations))
    hits_by_query = read_mmseqs_hits(Path(args.mmseqs_hits))

    ann_by_pid_iid: dict[tuple[str, str], list[Annotation]] = defaultdict(list)
    for ann in train_ann:
        ann_by_pid_iid[(ann.protein_id, ann.interpro_id)].append(ann)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "n_test_examples": 0,
        "n_with_sequence_hit": 0,
        "n_with_same_interpro_hit": 0,
        "n_with_projected_span": 0,
    }

    with open(out_path, "w") as fout:
        for test in test_ann:
            stats["n_test_examples"] += 1
            hits = hits_by_query.get(test.protein_id, [])
            if hits:
                stats["n_with_sequence_hit"] += 1
            candidates: list[Candidate] = []
            has_same_iid = False

            for hit in hits[: args.max_hits_per_query]:
                target = hit["target"]
                anns = ann_by_pid_iid.get((target, test.interpro_id), [])
                if not anns:
                    continue
                has_same_iid = True
                mapping = build_target_to_query_map(
                    hit["qseq"],
                    hit["tseq"],
                    int(hit["qstart"]),
                    int(hit["tstart"]),
                )
                for ann in anns:
                    projected = project_span(ann.start, ann.end, mapping)
                    if projected is None:
                        continue
                    pred_start, pred_end, proj_cov = projected
                    if proj_cov < args.min_projection_coverage:
                        continue
                    pred_start = max(0, min(pred_start, test.seq_len - 1))
                    pred_end = max(0, min(pred_end, test.seq_len - 1))
                    if pred_end < pred_start:
                        continue
                    score = float(hit["bits"]) * float(proj_cov)
                    candidates.append(
                        Candidate(
                            start=pred_start,
                            end=pred_end,
                            score=score,
                            bitscore=float(hit["bits"]),
                            pident=float(hit["pident"]),
                            projection_coverage=float(proj_cov),
                            train_protein_id=ann.protein_id,
                            train_sample_id=ann.sample_id,
                        )
                    )

            if has_same_iid:
                stats["n_with_same_interpro_hit"] += 1
            candidates = deduplicate_candidates(candidates)
            candidates.sort(key=lambda c: c.score, reverse=True)
            candidates = candidates[: args.top_k]
            if candidates:
                stats["n_with_projected_span"] += 1

            rec = {
                "sample_id": test.sample_id,
                "protein_id": test.protein_id,
                "interpro_id": test.interpro_id,
                "kind": test.kind,
                "sequence_length": test.seq_len,
                "gold_span": [test.start, test.end],
                "topk_spans": [
                    {
                        "start": c.start,
                        "end": c.end,
                        "score": c.score,
                        "bitscore": c.bitscore,
                        "pident": c.pident,
                        "projection_coverage": c.projection_coverage,
                        "train_protein_id": c.train_protein_id,
                        "train_sample_id": c.train_sample_id,
                    }
                    for c in candidates
                ],
            }
            fout.write(json.dumps(rec) + "\n")

    stats["sequence_hit_coverage"] = stats["n_with_sequence_hit"] / max(
        1, stats["n_test_examples"]
    )
    stats["same_interpro_hit_coverage"] = stats["n_with_same_interpro_hit"] / max(
        1, stats["n_test_examples"]
    )
    stats["projected_span_coverage"] = stats["n_with_projected_span"] / max(
        1, stats["n_test_examples"]
    )
    summary_path = out_path.with_suffix(".summary.json")
    with open(summary_path, "w") as fout:
        json.dump(stats, fout, indent=2)
    print(json.dumps(stats, indent=2), flush=True)


def deduplicate_candidates(candidates: list[Candidate]) -> list[Candidate]:
    best: dict[tuple[int, int], Candidate] = {}
    for cand in candidates:
        key = (cand.start, cand.end)
        if key not in best or cand.score > best[key].score:
            best[key] = cand
    return list(best.values())


def span_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start) + 1)
    union = max(a_end, b_end) - min(a_start, b_start) + 1
    return inter / max(union, 1)


def span_recall(pred_s: int, pred_e: int, gt_s: int, gt_e: int) -> float:
    inter = max(0, min(pred_e, gt_e) - max(pred_s, gt_s) + 1)
    return inter / max(gt_e - gt_s + 1, 1)


def span_precision(pred_s: int, pred_e: int, gt_s: int, gt_e: int) -> float:
    inter = max(0, min(pred_e, gt_e) - max(pred_s, gt_s) + 1)
    return inter / max(pred_e - pred_s + 1, 1)


def boundary_mae(pred_s: int, pred_e: int, gt_s: int, gt_e: int) -> float:
    return float(abs(pred_s - gt_s) + abs(pred_e - gt_e))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def cmd_evaluate(args: argparse.Namespace) -> None:
    records = [rec for rec in jsonl_records(Path(args.predictions))]
    metrics = aggregate_records(records, top_k=args.top_k)
    multi = aggregate_multi_gt(records, top_k=args.top_k)

    out = {
        "method": args.method_name,
        "predictions": args.predictions,
        "metrics": metrics,
        "multi_gt_metrics": multi,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as fout:
        json.dump(out, fout, indent=2)
    write_summary_tsv(out, output.with_suffix(".tsv"))
    print_table(args.method_name, metrics)
    print_multi_table(args.method_name, multi, top_k=args.top_k)
    print(f"Wrote {output}", flush=True)


def aggregate_records(records: list[dict], top_k: int) -> dict[str, dict[str, float]]:
    by_subset: dict[str, list[dict]] = {"overall": records}
    for kind in ("domain", "site"):
        by_subset[kind] = [r for r in records if r.get("kind") == kind]
    return {subset: aggregate_subset(rows, top_k) for subset, rows in by_subset.items()}


def aggregate_subset(records: list[dict], top_k: int) -> dict[str, float]:
    vals: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        gt_s, gt_e = [int(x) for x in rec["gold_span"]]
        topk = rec.get("topk_spans", []) or []
        if not topk:
            vals["iou@1"].append(0.0)
            vals["recall@1"].append(0.0)
            vals["precision@1"].append(0.0)
            vals["f1@1"].append(0.0)
            vals["boundary_mae@1"].append(float(rec.get("sequence_length", 0)))
            vals["hit_at_pm2@1"].append(0.0)
            vals["hit_at_pm5@1"].append(0.0)
            vals["iou_best@10"].append(0.0)
            vals["hit_at_pm2@10"].append(0.0)
            vals["hit_at_pm5@10"].append(0.0)
            vals["has_prediction"].append(0.0)
            continue

        first = topk[0]
        ps, pe = int(first["start"]), int(first["end"])
        prec = span_precision(ps, pe, gt_s, gt_e)
        rec_val = span_recall(ps, pe, gt_s, gt_e)
        f1 = 2.0 * prec * rec_val / max(prec + rec_val, 1e-12)
        vals["iou@1"].append(span_iou(ps, pe, gt_s, gt_e))
        vals["recall@1"].append(rec_val)
        vals["precision@1"].append(prec)
        vals["f1@1"].append(f1)
        vals["boundary_mae@1"].append(boundary_mae(ps, pe, gt_s, gt_e))
        vals["hit_at_pm2@1"].append(float(abs(ps - gt_s) <= 2 and abs(pe - gt_e) <= 2))
        vals["hit_at_pm5@1"].append(float(abs(ps - gt_s) <= 5 and abs(pe - gt_e) <= 5))
        topk_limited = topk[:top_k]
        ious = [
            span_iou(int(c["start"]), int(c["end"]), gt_s, gt_e) for c in topk_limited
        ]
        vals["iou_best@10"].append(max(ious) if ious else 0.0)
        vals["hit_at_pm2@10"].append(
            float(
                any(
                    abs(int(c["start"]) - gt_s) <= 2
                    and abs(int(c["end"]) - gt_e) <= 2
                    for c in topk_limited
                )
            )
        )
        vals["hit_at_pm5@10"].append(
            float(
                any(
                    abs(int(c["start"]) - gt_s) <= 5
                    and abs(int(c["end"]) - gt_e) <= 5
                    for c in topk_limited
                )
            )
        )
        vals["has_prediction"].append(1.0)

    out = {"n_samples": float(len(records))}
    for key, value in vals.items():
        out[key] = mean(value)
    return out


def aggregate_multi_gt(records: list[dict], top_k: int) -> dict[str, dict[str, float]]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        grouped[(rec["protein_id"], rec["interpro_id"])].append(rec)

    groups = []
    for (pid, iid), rows in grouped.items():
        gt_spans = [tuple(map(int, row["gold_span"])) for row in rows]
        topk = rows[0].get("topk_spans", []) or []
        kind = rows[0].get("kind", "")
        groups.append({"pid": pid, "iid": iid, "kind": kind, "gt": gt_spans, "topk": topk})

    subsets = {
        "overall": groups,
        "site": [g for g in groups if g["kind"] == "site"],
        "domain": [g for g in groups if g["kind"] == "domain"],
        "visible_multi": [g for g in groups if len(g["gt"]) >= 2],
        "visible_multi_site": [g for g in groups if g["kind"] == "site" and len(g["gt"]) >= 2],
        "visible_multi_domain": [
            g for g in groups if g["kind"] == "domain" and len(g["gt"]) >= 2
        ],
    }
    return {name: aggregate_multi_subset(rows, top_k) for name, rows in subsets.items()}


def aggregate_multi_subset(groups: list[dict], top_k: int) -> dict[str, float]:
    out: dict[str, float] = {
        "n_groups": float(len(groups)),
        "n_groups_multi": float(sum(1 for g in groups if len(g["gt"]) >= 2)),
    }
    for thr_name, threshold in (("iou30", 0.30), ("iou50", 0.50), ("iou70", 0.70)):
        recalls = []
        all_hits = []
        for g in groups:
            gt_spans = g["gt"]
            preds = g.get("topk", [])[:top_k]
            if not gt_spans:
                continue
            hit_count = 0
            for gt_s, gt_e in gt_spans:
                best = max(
                    [
                        span_iou(int(p["start"]), int(p["end"]), gt_s, gt_e)
                        for p in preds
                    ]
                    or [0.0]
                )
                if best >= threshold:
                    hit_count += 1
            recalls.append(hit_count / len(gt_spans))
            all_hits.append(float(hit_count == len(gt_spans)))
        out[f"multi_site_recall@{top_k}_{thr_name}"] = mean(recalls)
        out[f"multi_site_all_hit@{top_k}_{thr_name}"] = mean(all_hits)

    mean_ious = []
    for g in groups:
        preds = g.get("topk", [])[:top_k]
        per_gt = []
        for gt_s, gt_e in g["gt"]:
            per_gt.append(
                max(
                    [
                        span_iou(int(p["start"]), int(p["end"]), gt_s, gt_e)
                        for p in preds
                    ]
                    or [0.0]
                )
            )
        if per_gt:
            mean_ious.append(mean(per_gt))
    out[f"multi_site_mean_iou@{top_k}"] = mean(mean_ious)
    return out


def print_table(method_name: str, metrics: dict[str, dict[str, float]]) -> None:
    print(f"\n=== {method_name} ===")
    cols = [
        "n_samples",
        "has_prediction",
        "iou@1",
        "boundary_mae@1",
        "iou_best@10",
        "recall@1",
        "precision@1",
        "f1@1",
    ]
    print("subset\t" + "\t".join(cols))
    for subset in ("overall", "domain", "site"):
        row = metrics.get(subset, {})
        values = []
        for col in cols:
            val = row.get(col, 0.0)
            values.append(f"{int(val)}" if col == "n_samples" else f"{val:.4f}")
        print(subset + "\t" + "\t".join(values))


def print_multi_table(method_name: str, metrics: dict[str, dict[str, float]], top_k: int) -> None:
    print(f"\n=== {method_name} multi-GT ===")
    cols = [
        "n_groups",
        "n_groups_multi",
        f"multi_site_recall@{top_k}_iou50",
        f"multi_site_recall@{top_k}_iou70",
        f"multi_site_all_hit@{top_k}_iou50",
        f"multi_site_mean_iou@{top_k}",
    ]
    print("subset\t" + "\t".join(cols))
    for subset in ("overall", "site", "domain", "visible_multi", "visible_multi_site"):
        row = metrics.get(subset, {})
        values = []
        for col in cols:
            val = row.get(col, 0.0)
            values.append(f"{int(val)}" if col.startswith("n_") else f"{val:.4f}")
        print(subset + "\t" + "\t".join(values))


def write_summary_tsv(out: dict, path: Path) -> None:
    with open(path, "w", newline="") as fout:
        writer = csv.writer(fout, delimiter="\t")
        writer.writerow(["section", "subset", "metric", "value"])
        for subset, metrics in out["metrics"].items():
            for key, value in metrics.items():
                writer.writerow(["single", subset, key, value])
        for subset, metrics in out["multi_gt_metrics"].items():
            for key, value in metrics.items():
                writer.writerow(["multi", subset, key, value])


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--test-jsonl", required=True)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("print-mmseqs-command")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_print_mmseqs_command)

    p = sub.add_parser("project")
    p.add_argument("--train-annotations", required=True)
    p.add_argument("--test-annotations", required=True)
    p.add_argument("--mmseqs-hits", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--max-hits-per-query", type=int, default=100)
    p.add_argument("--min-projection-coverage", type=float, default=0.0)
    p.set_defaults(func=cmd_project)

    p = sub.add_parser("evaluate")
    p.add_argument("--predictions", required=True)
    p.add_argument("--method-name", default="MMseqs2 homology transfer")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
