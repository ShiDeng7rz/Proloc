from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize paired true-query versus matched wrong-query ProLoc outputs. "
            "Wrong-query outputs are averaged within each original sample first."
        )
    )
    parser.add_argument("--true-output", required=True)
    parser.add_argument("--wrong-output", required=True)
    parser.add_argument("--wrong-jsonl-gz", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_wrong_meta(path: str | Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            meta[str(row["sample_id"])] = row
    return meta


def safe_mean(values: list[float]) -> float | None:
    filtered = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not filtered:
        return None
    return float(mean(filtered))


def span_center(span: Any) -> float | None:
    if not span or len(span) < 2:
        return None
    return (float(span[0]) + float(span[1])) / 2.0


def boundary_mae(predicted_span: Any, gold_span: Any) -> float | None:
    if not predicted_span or not gold_span:
        return None
    if len(predicted_span) < 2 or len(gold_span) < 2:
        return None
    return (
        abs(float(predicted_span[0]) - float(gold_span[0]))
        + abs(float(predicted_span[1]) - float(gold_span[1]))
    ) / 2.0


def metric_from_sample(sample: dict[str, Any]) -> dict[str, float | None]:
    true_center = span_center(sample.get("predicted_span"))
    gold_center = span_center(sample.get("gold_span"))
    center_error = (
        None if true_center is None or gold_center is None else abs(true_center - gold_center)
    )
    return {
        "iou_at_1": sample.get("top1_iou"),
        "best_iou_at_10": sample.get("best_iou_at_k"),
        "top10_avg_iou": sample.get("topk_avg_iou"),
        "gt_score": sample.get("positive_mean_score"),
        "background_score": sample.get("background_mean_score"),
        "boundary_mae": boundary_mae(sample.get("predicted_span"), sample.get("gold_span")),
        "center_error": center_error,
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "iou_at_1",
        "best_iou_at_10",
        "top10_avg_iou",
        "gt_score",
        "background_score",
        "boundary_mae",
        "center_error",
        "prediction_shift_vs_true",
    ]
    return {
        key: safe_mean([record.get(key) for record in records])
        for key in keys
        if safe_mean([record.get(key) for record in records]) is not None
    }


def paired_summary(
    true_output: dict[str, Any],
    wrong_output: dict[str, Any],
    wrong_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    true_by_original = {
        str(sample["sample_id"]): sample
        for sample in true_output.get("per_sample", [])
        if sample.get("sample_id") is not None
    }

    wrong_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in wrong_output.get("per_sample", []):
        sample_id = str(sample.get("sample_id"))
        meta = wrong_meta.get(sample_id)
        if not meta:
            continue
        original_sample_id = str(meta["original_sample_id"])
        wrong_grouped[original_sample_id].append(sample)

    paired_records: list[dict[str, Any]] = []
    for original_sample_id, wrong_samples in sorted(wrong_grouped.items()):
        true_sample = true_by_original.get(original_sample_id)
        if true_sample is None:
            continue

        true_metrics = metric_from_sample(true_sample)
        true_pred_center = span_center(true_sample.get("predicted_span"))
        wrong_metric_rows = []
        for wrong_sample in wrong_samples:
            row = metric_from_sample(wrong_sample)
            wrong_pred_center = span_center(wrong_sample.get("predicted_span"))
            row["prediction_shift_vs_true"] = (
                None
                if true_pred_center is None or wrong_pred_center is None
                else abs(true_pred_center - wrong_pred_center)
            )
            wrong_metric_rows.append(row)

        wrong_avg = {
            key: safe_mean([row.get(key) for row in wrong_metric_rows])
            for key in wrong_metric_rows[0]
        }
        record = {
            "sample_id": original_sample_id,
            "protein_id": true_sample.get("protein_id"),
            "interpro_id": true_sample.get("interpro_id"),
            "kind": true_sample.get("kind"),
            "site_type": true_sample.get("site_type"),
            "n_wrong_queries": len(wrong_samples),
        }
        for key, value in true_metrics.items():
            record[f"true_{key}"] = value
        for key, value in wrong_avg.items():
            record[f"wrong_{key}"] = value
            true_value = true_metrics.get(key)
            if true_value is not None and value is not None:
                record[f"delta_{key}"] = float(true_value) - float(value)
        paired_records.append(record)

    def subset_records(kind: str | None) -> list[dict[str, Any]]:
        if kind is None:
            return paired_records
        return [record for record in paired_records if record.get("kind") == kind]

    summary = {
        "n_true_samples": len(true_by_original),
        "n_wrong_samples": len(wrong_output.get("per_sample", [])),
        "n_paired_original_samples": len(paired_records),
        "overall": summarize_records(paired_records),
        "domain": summarize_records(subset_records("domain")),
        "site": summarize_records(subset_records("site")),
    }
    for section in ("overall", "domain", "site"):
        records = paired_records if section == "overall" else subset_records(section)
        for metric in (
            "iou_at_1",
            "best_iou_at_10",
            "gt_score",
            "boundary_mae",
            "center_error",
        ):
            true_key = f"true_{metric}"
            wrong_key = f"wrong_{metric}"
            delta_key = f"delta_{metric}"
            summary[section][true_key] = safe_mean([r.get(true_key) for r in records])
            summary[section][wrong_key] = safe_mean([r.get(wrong_key) for r in records])
            summary[section][delta_key] = safe_mean([r.get(delta_key) for r in records])
    return summary


def main() -> None:
    args = parse_args()
    true_output = load_json(args.true_output)
    wrong_output = load_json(args.wrong_output)
    wrong_meta = load_wrong_meta(args.wrong_jsonl_gz)
    summary = paired_summary(true_output, wrong_output, wrong_meta)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, sort_keys=True)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
