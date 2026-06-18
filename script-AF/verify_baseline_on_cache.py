"""Verify cache quality by running the attention baseline ckpt on the cache.

After rebuilding the cache (e.g. with --deterministic-attention), this script
loads the attention baseline checkpoint and evaluates valid_5k patch_iou
**through the cached forward path**. If the cache matches the live forward
that the baseline was trained on, patch_iou should reproduce the baseline's
0.8208 number; if it lands much lower (≤ 0.78), the cache still has a
numerical shift and is not safe to use for cached training without head
adaptation.

Usage:
    /home/nfs05/anaconda3/envs/lps-protst/bin/python \\
        script-AF/verify_baseline_on_cache.py \\
        --ckpt residue_classify_esm2_protst_attn_output/ckpt_epoch_9.pth \\
        --cache /home/zfs01/liups/tex2pat_feature_cache/protst_official_v2_packed_det \\
        --valid /home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit/valid_5k.jsonl.gz \\
        --cache-source-jsonl /home/zfs01/liups/tex2pat-pylate/datasets/valid.jsonl.gz \\
        --config residue_classify_esm2_protst_attn_af/config.yaml \\
        --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader, Subset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--valid", default=None,
                        help="jsonl.gz of sample_ids to eval (e.g. valid_5k). "
                             "Omit to evaluate the full cache split.")
    parser.add_argument("--cache-source-jsonl", default=None,
                        help="full jsonl the cache was packed from. "
                             "Required only when --valid is a subset.")
    parser.add_argument("--split", default="valid",
                        choices=("valid", "test", "train"),
                        help="Cache split to evaluate against.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, repo_root)
    sys.path.insert(0, os.path.join(repo_root, "script-AF"))

    # ``metrics.py`` lives under several ``residue_classify_*/`` output dirs
    # (all the same file). The run_residue_classify_attn_af.py training entry
    # picks it up via the user's shell environment at runtime, but a fresh
    # python invocation will not — so load it explicitly here from a known
    # location to avoid an environment-dependent ImportError.
    import importlib.util as _ilu
    _metrics_spec = _ilu.spec_from_file_location(
        "metrics",
        os.path.join(repo_root, "residue_classify_esm2_protst_attn", "metrics.py"),
    )
    metrics = _ilu.module_from_spec(_metrics_spec)
    sys.modules["metrics"] = metrics
    _metrics_spec.loader.exec_module(metrics)
    build_sample_prediction = metrics.build_sample_prediction

    import cached_dataset
    import run_residue_classify_attn_af as af
    from script.run_region_contrast import load_config

    device = torch.device(args.device)
    cfg = load_config(args.config)

    print("[1/4] Building model + loading attn baseline ckpt")
    model = af.build_model_attn_af(cfg, device)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    payload = state.get("model", state)
    missing, unexpected = model.load_state_dict(payload, strict=False)
    print(f"     loaded; missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    if args.valid is None:
        print(f"[2/4] Full-split eval mode ({args.split} cache)")
        indices = None
    else:
        if args.cache_source_jsonl is None:
            raise ValueError(
                "--cache-source-jsonl is required when --valid is given (the "
                "cache index is row-aligned with the source jsonl)."
            )
        print(f"[2/4] Resolving sids from {os.path.basename(args.valid)} "
              f"→ cache idx via {os.path.basename(args.cache_source_jsonl)}")
        indices = af._resolve_eval_subset_indices(
            sid_jsonl=args.valid,
            cache_source_jsonl=args.cache_source_jsonl,
        )
        print(f"     {len(indices)} indices resolved")

    print(f"[3/4] Reading cached features from {args.cache} (split={args.split})")
    valid_full = cached_dataset.PackedCachedDataset(args.cache, split=args.split)

    # Sanity: confirm cache row order matches cache_source_jsonl (when given).
    # If the rebuilt cache shuffled samples, the indices built from the source
    # jsonl would point at the wrong samples and the metric would silently be
    # garbage. We spot-check the first 8 anchors.
    if indices is not None:
        import gzip
        import json as _json
        open_fn = gzip.open if args.cache_source_jsonl.endswith(".gz") else open
        expected_sids: list[tuple[int, str]] = []
        with open_fn(args.cache_source_jsonl, "rt", encoding="utf-8") as fp:
            wanted_idx_set = set(indices[:8])
            max_needed = max(wanted_idx_set)
            for line_idx, line in enumerate(fp):
                if line_idx in wanted_idx_set:
                    expected_sids.append((line_idx, _json.loads(line)["sample_id"]))
                if line_idx > max_needed:
                    break
        for line_idx, expected_sid in expected_sids:
            cache_sid = str(valid_full[line_idx].get("sample_id", ""))
            if cache_sid != expected_sid:
                raise RuntimeError(
                    f"Cache layout drift: jsonl row {line_idx} sid={expected_sid[:16]}.. "
                    f"but cache[{line_idx}].sample_id={cache_sid[:16]}.. "
                    f"Cache row order does not match --cache-source-jsonl. "
                    f"Aborting; metric numbers from this verify run would be invalid."
                )
        print(f"     sample_id layout check: passed on {len(expected_sids)} anchors")
        valid_subset = Subset(valid_full, indices)
    else:
        valid_subset = valid_full
        print(f"     full-split eval ({len(valid_subset)} samples)")
    loader = DataLoader(
        valid_subset, batch_size=args.batch_size, shuffle=False, num_workers=2,
        collate_fn=cached_dataset.cached_eval_collate, pin_memory=True,
    )
    print(f"     subset len={len(valid_subset)}, batches={len(loader)}")

    print("[4/4] Running cached forward + patch_iou metric")
    me_cfg = cfg.get("metric_eval", {}) or {}
    eval_top_k = int(me_cfg.get("top_k", 10))
    eval_threshold = float(me_cfg.get("threshold", 0.5))
    eval_smoothing = int(me_cfg.get("smoothing", 9))

    iou_list: list[float] = []
    hit1_list: list[float] = []
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            residue_feature = batch["residue_feature"].to(device, non_blocking=True)
            num_residues = batch["num_residues"].to(device, non_blocking=True)
            text_feature = batch["text_feature"].to(device, non_blocking=True)
            text_token_feature = batch["text_token_feature"].to(device, non_blocking=True)
            text_token_mask = batch["text_token_mask"].to(device, non_blocking=True)

            logit, num_out, _ = model.forward_cached(
                residue_feature=residue_feature,
                num_residues=num_residues,
                text_feature=text_feature,
                text_token_feature=text_token_feature,
                text_token_mask=text_token_mask,
            )
            offset = 0
            for i, n in enumerate(num_out.tolist()):
                sample_logits = logit[offset:offset + n].detach()
                meta = batch["metas"][i]
                gold_start = int(meta["start"])
                gold_end = int(meta["end"])
                valid_mask = torch.ones(n, dtype=torch.bool, device=device)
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
                    top_k=eval_top_k,
                    threshold=eval_threshold,
                    smoothing_kernel_size=eval_smoothing,
                )
                iou_list.append(float(sp.top1_iou))
                hit1_list.append(float(sp.hit_at_1))
                offset += n
    elapsed = time.time() - t0

    patch_iou = sum(iou_list) / max(len(iou_list), 1)
    hit_at_1 = sum(hit1_list) / max(len(hit1_list), 1)
    print(f"\n=== Baseline ckpt on new cache ===")
    print(f"  samples       : {len(iou_list)}")
    print(f"  patch_iou     : {patch_iou:.4f}")
    print(f"  hit_at_1      : {hit_at_1:.4f}")
    print(f"  elapsed       : {elapsed:.1f}s")
    print()
    if patch_iou >= 0.81:
        print("VERDICT: cache matches baseline live forward.  Safe to use for cached training.")
    elif patch_iou >= 0.78:
        print("VERDICT: cache has small shift but acceptable.  Cached training viable, expect small headroom.")
    else:
        print("VERDICT: cache still shifted significantly.  Investigate kernel / batch_size mismatch.")


if __name__ == "__main__":
    main()
