from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any


@dataclass(frozen=True)
class IdMeta:
    interpro_id: str
    kind: str
    site_type: str | None
    function_text: str
    train_freq: int
    median_len: float
    len_bin: str
    freq_bin: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a matched wrong-query control set for ProLoc. The true target "
            "span and main interpro_id are preserved; only the input function_text "
            "is replaced by a matched wrong functional description."
        )
    )
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--valid-jsonl", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--output-jsonl-gz", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def iter_jsonl_gz(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize_text(text: Any) -> str:
    return " ".join(str(text or "").lower().strip().split())


def row_kind(row: dict[str, Any]) -> str:
    return str(row.get("kind") or row.get("region_type") or "").lower()


def row_site_type(row: dict[str, Any]) -> str | None:
    value = row.get("site_type") or row.get("site_subtype")
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def row_length(row: dict[str, Any]) -> int:
    if row.get("length") is not None:
        return max(1, int(row["length"]))
    return max(1, int(row["end"]) - int(row["start"]) + 1)


def length_bin(kind: str, length: float) -> str:
    if kind == "domain":
        if length <= 50:
            return "<=50"
        if length <= 100:
            return "<=100"
        if length <= 200:
            return "<=200"
        if length <= 400:
            return "<=400"
        return ">400"
    if length <= 5:
        return "<=5"
    if length <= 15:
        return "<=15"
    if length <= 30:
        return "<=30"
    return ">30"


def freq_bin(freq: int) -> str:
    if freq <= 10:
        return "<=10"
    if freq <= 50:
        return "<=50"
    if freq <= 100:
        return "<=100"
    if freq <= 200:
        return "<=200"
    return ">200"


def stable_wrong_sample_id(original_sample_id: str, wrong_id: str, rank: int) -> str:
    payload = f"{original_sample_id}\t{wrong_id}\t{rank}".encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()
    return f"{original_sample_id}::wrong{rank}::{digest[:10]}"


def build_id_meta(train_rows: list[dict[str, Any]]) -> dict[str, IdMeta]:
    lengths_by_id: dict[str, list[int]] = defaultdict(list)
    kinds_by_id: dict[str, Counter[str]] = defaultdict(Counter)
    site_types_by_id: dict[str, Counter[str | None]] = defaultdict(Counter)
    texts_by_id: dict[str, Counter[str]] = defaultdict(Counter)

    for row in train_rows:
        interpro_id = str(row["interpro_id"])
        kind = row_kind(row)
        lengths_by_id[interpro_id].append(row_length(row))
        kinds_by_id[interpro_id][kind] += 1
        site_types_by_id[interpro_id][row_site_type(row)] += 1
        texts_by_id[interpro_id][str(row.get("function_text") or "")] += 1

    meta: dict[str, IdMeta] = {}
    for interpro_id, lengths in lengths_by_id.items():
        kind = kinds_by_id[interpro_id].most_common(1)[0][0]
        site_type = site_types_by_id[interpro_id].most_common(1)[0][0]
        function_text = texts_by_id[interpro_id].most_common(1)[0][0]
        train_freq = len(lengths)
        med_len = float(median(lengths))
        meta[interpro_id] = IdMeta(
            interpro_id=interpro_id,
            kind=kind,
            site_type=site_type,
            function_text=function_text,
            train_freq=train_freq,
            median_len=med_len,
            len_bin=length_bin(kind, med_len),
            freq_bin=freq_bin(train_freq),
        )
    return meta


def build_protein_known_ids(rows: list[dict[str, Any]]) -> dict[str, set[str]]:
    known: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        known[str(row["protein_id"])].add(str(row["interpro_id"]))
    return known


def candidate_pool(
    row: dict[str, Any],
    id_meta: dict[str, IdMeta],
    protein_known_ids: dict[str, set[str]],
) -> tuple[list[IdMeta], str]:
    true_id = str(row["interpro_id"])
    protein_id = str(row["protein_id"])
    kind = row_kind(row)
    site_type = row_site_type(row)
    true_text = normalize_text(row.get("function_text"))
    true_len_bin = length_bin(kind, row_length(row))
    true_freq_bin = id_meta.get(true_id).freq_bin if true_id in id_meta else None
    blocked_ids = protein_known_ids.get(protein_id, set()) | {true_id}

    base = [
        meta
        for meta in id_meta.values()
        if meta.interpro_id not in blocked_ids
        and meta.kind == kind
        and normalize_text(meta.function_text) != true_text
    ]
    if not base:
        return [], "none"

    def by_site_type(items: list[IdMeta]) -> list[IdMeta]:
        if kind != "site" or site_type is None:
            return items
        same = [meta for meta in items if meta.site_type == site_type]
        return same or items

    type_matched = by_site_type(base)

    strict = [
        meta
        for meta in type_matched
        if meta.len_bin == true_len_bin
        and (true_freq_bin is None or meta.freq_bin == true_freq_bin)
    ]
    if strict:
        return strict, "strict_len_freq"

    len_only = [meta for meta in type_matched if meta.len_bin == true_len_bin]
    if len_only:
        return len_only, "len_only"

    if type_matched:
        return type_matched, "type_or_subtype"

    return base, "kind_only"


def choose_wrong_ids(
    row: dict[str, Any],
    id_meta: dict[str, IdMeta],
    protein_known_ids: dict[str, set[str]],
    k: int,
    rng: random.Random,
) -> tuple[list[IdMeta], str, bool]:
    pool, level = candidate_pool(row, id_meta, protein_known_ids)
    if not pool:
        return [], level, False
    pool = sorted(pool, key=lambda meta: meta.interpro_id)
    if len(pool) >= k:
        return rng.sample(pool, k), level, False
    selected = list(pool)
    selected.extend(rng.choices(pool, k=k - len(pool)))
    return selected, level, True


def build_wrong_rows(
    test_rows: list[dict[str, Any]],
    id_meta: dict[str, IdMeta],
    protein_known_ids: dict[str, set[str]],
    k: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    wrong_rows: list[dict[str, Any]] = []
    match_level_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    replacement_count = 0
    skipped: list[dict[str, Any]] = []

    for row in test_rows:
        selected, match_level, with_replacement = choose_wrong_ids(
            row=row,
            id_meta=id_meta,
            protein_known_ids=protein_known_ids,
            k=k,
            rng=rng,
        )
        if not selected:
            skipped.append(
                {
                    "sample_id": row.get("sample_id"),
                    "protein_id": row.get("protein_id"),
                    "interpro_id": row.get("interpro_id"),
                    "kind": row_kind(row),
                    "site_type": row_site_type(row),
                }
            )
            continue

        match_level_counts[match_level] += len(selected)
        kind_counts[row_kind(row)] += len(selected)
        replacement_count += int(with_replacement)

        for rank, wrong_meta in enumerate(selected):
            new_row = dict(row)
            original_sample_id = str(row.get("sample_id") or "")
            true_text = str(row.get("function_text") or "")
            new_row["sample_id"] = stable_wrong_sample_id(
                original_sample_id=original_sample_id,
                wrong_id=wrong_meta.interpro_id,
                rank=rank,
            )
            new_row["function_text"] = wrong_meta.function_text
            new_row["original_sample_id"] = original_sample_id
            new_row["true_interpro_id"] = str(row["interpro_id"])
            new_row["true_function_text"] = true_text
            new_row["wrong_interpro_id"] = wrong_meta.interpro_id
            new_row["wrong_function_text"] = wrong_meta.function_text
            new_row["wrong_query_rank"] = rank
            new_row["wrong_match_level"] = match_level
            new_row["wrong_train_freq"] = wrong_meta.train_freq
            new_row["wrong_median_len"] = wrong_meta.median_len
            new_row["wrong_len_bin"] = wrong_meta.len_bin
            new_row["wrong_freq_bin"] = wrong_meta.freq_bin
            new_row["wrong_site_type"] = wrong_meta.site_type
            new_row["wrong_sampled_with_replacement"] = with_replacement
            wrong_rows.append(new_row)

    summary = {
        "k": k,
        "seed": seed,
        "num_original_rows": len(test_rows),
        "num_wrong_rows": len(wrong_rows),
        "num_skipped_original_rows": len(skipped),
        "num_original_rows_with_replacement": replacement_count,
        "match_level_counts": dict(match_level_counts),
        "kind_counts": dict(kind_counts),
        "skipped_examples_first_20": skipped[:20],
    }
    return wrong_rows, summary


def write_jsonl_gz(rows: list[dict[str, Any]], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    train_rows = iter_jsonl_gz(args.train_jsonl)
    valid_rows = iter_jsonl_gz(args.valid_jsonl)
    test_rows = iter_jsonl_gz(args.test_jsonl)

    id_meta = build_id_meta(train_rows)
    protein_known_ids = build_protein_known_ids(train_rows + valid_rows + test_rows)
    wrong_rows, summary = build_wrong_rows(
        test_rows=test_rows,
        id_meta=id_meta,
        protein_known_ids=protein_known_ids,
        k=args.k,
        seed=args.seed,
    )
    summary.update(
        {
            "train_jsonl": str(args.train_jsonl),
            "valid_jsonl": str(args.valid_jsonl),
            "test_jsonl": str(args.test_jsonl),
            "output_jsonl_gz": str(args.output_jsonl_gz),
            "num_train_ids": len(id_meta),
        }
    )

    write_jsonl_gz(wrong_rows, args.output_jsonl_gz)
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, sort_keys=True)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
