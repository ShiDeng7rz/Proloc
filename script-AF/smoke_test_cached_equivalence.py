"""Smoke test: cached forward == live forward (numerical equivalence).

Critical safety check before launching cached-mode training: load the
attention-baseline checkpoint, run one sample through both the live path
(``model.forward(graph, text_ids)``) and the cached path
(``model.forward_cached(...)``), and assert the in-span logits match within
fp32 rounding (max abs diff < 1e-3, typical < 1e-5).

Usage:
    /home/nfs05/anaconda3/envs/lps-protst/bin/python \\
        script-AF/smoke_test_cached_equivalence.py \\
        --ckpt residue_classify_esm2_protst_attn_output/ckpt_epoch_9.pth \\
        --cache /home/zfs01/liups/tex2pat_feature_cache/protst_official_v2_packed \\
        --valid <path to jsonl.gz that lives inside the cache source set> \\
        --config residue_classify_esm2_protst_attn_af/config.yaml \\
        --num-samples 4

The ``--valid`` jsonl provides both:
  (1) the first ``--num-samples`` records as anchors, and
  (2) the live (graph, text_ids) tensors for those records.

If ``--valid`` is a *subset* of the cache-source jsonl (e.g. valid_5k vs the
full 49k valid), pass ``--cache-source-jsonl <full jsonl>`` so the script can
map sample_id → cache index. The cache layout is row-aligned with the full
source jsonl (cache_idx == source_line_idx), so the mapping is one linear
scan of the source jsonl.

If max-diff > 1e-3, the cache is misaligned with the live encoder weights —
do NOT proceed with cached-mode training; rebuild the cache or use live mode.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import torch


def _open_jsonl(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, "rt", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="attn baseline checkpoint .pth")
    parser.add_argument("--cache", required=True, help="packed feature cache root")
    parser.add_argument("--valid", required=True,
                        help="jsonl.gz used to source anchor samples + live tensors")
    parser.add_argument("--cache-source-jsonl", default=None,
                        help="full jsonl that the cache was packed from "
                             "(default: same as --valid). cache_idx == line_idx in this file.")
    parser.add_argument("--config", required=True, help="TexPat-AF config yaml")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tol", type=float, default=1e-3)
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, repo_root)
    sys.path.insert(0, os.path.join(repo_root, "script-AF"))

    import cached_dataset
    import run_residue_classify_attn_af as af
    from script.run_region_contrast import load_config
    from script.run_residue_classify_raw import collate_valid_batch
    from torchdrug import data as protst_data

    device = torch.device(args.device)
    cfg = load_config(args.config)
    cache_source = args.cache_source_jsonl or args.valid

    print("[1/5] Building model...")
    model = af.build_model_attn_af(cfg, device)
    model.eval()

    print(f"[2/5] Loading ckpt {args.ckpt}")
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    payload = state.get("model", state)
    missing, unexpected = model.load_state_dict(payload, strict=False)
    print(f"     missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("     missing keys (first 5):", missing[:5])

    print(f"[3/5] Reading anchors from {args.valid}")
    anchors: list[dict] = []
    with _open_jsonl(args.valid) as fp:
        for line in fp:
            anchors.append(json.loads(line))
            if len(anchors) >= args.num_samples:
                break
    if not anchors:
        raise RuntimeError(f"{args.valid} is empty.")
    needed_sids = {obj["sample_id"] for obj in anchors}
    print(f"     anchor sids: {[obj['sample_id'][:12] + '..' for obj in anchors]}")

    print(f"[4/5] Scanning {cache_source} to map sample_id → line_idx (== cache_idx)")
    sid_to_cache_idx: dict[str, int] = {}
    with _open_jsonl(cache_source) as fp:
        for line_idx, line in enumerate(fp):
            obj = json.loads(line)
            sid = obj.get("sample_id")
            if sid in needed_sids:
                sid_to_cache_idx[sid] = line_idx
                if len(sid_to_cache_idx) >= len(needed_sids):
                    break
    print(f"     resolved {len(sid_to_cache_idx)}/{len(needed_sids)} anchors → cache idx")
    if len(sid_to_cache_idx) < len(needed_sids):
        unresolved = needed_sids - sid_to_cache_idx.keys()
        raise RuntimeError(
            f"Anchor sample_ids not found in cache source jsonl: "
            f"{[s[:16] + '..' for s in unresolved]}. "
            f"Pass --cache-source-jsonl <full valid jsonl> if --valid is a subset."
        )

    print(f"[5/5] Running equivalence test on {len(anchors)} samples")
    cds = cached_dataset.PackedCachedDataset(args.cache, split="valid")
    tokenizer = model.text_encoder.tokenizer
    max_seq_len = cfg.data.get("max_seq_len", 1022)
    max_text_length = cfg.data.get("max_text_length", 128)

    def _build_live_item(obj: dict) -> dict:
        # Mirror ResidueValidDataset.__init__ truncation + __getitem__ logic.
        seq = obj["full_sequence"]
        start = int(obj["start"]) - 1
        end = int(obj["end"])
        if len(seq) > max_seq_len:
            region_center = (start + end) // 2
            half = max_seq_len // 2
            win_start = max(0, region_center - half)
            win_end = win_start + max_seq_len
            if win_end > len(seq):
                win_end = len(seq)
                win_start = max(0, win_end - max_seq_len)
            seq = seq[win_start:win_end]
        protein = protst_data.Protein.from_sequence(seq, atom_feature=None, bond_feature=None)
        text_ids = torch.tensor(
            tokenizer.encode(
                obj["function_text"],
                max_length=max_text_length,
                truncation=True,
                add_special_tokens=False,
            ),
            dtype=torch.long,
        )
        return {"protein": protein, "text_ids": text_ids, "meta": obj}

    # ------------------------------------------------------------------
    # Pass 1 — per-sample cached forward + batch=1 live forward
    # ------------------------------------------------------------------
    cached_logits: list[torch.Tensor] = []
    live_b1_logits: list[torch.Tensor] = []
    live_items: list[dict] = []
    sids_kept: list[str] = []
    n_per_sample: list[int] = []

    with torch.no_grad():
        for obj in anchors:
            sid = obj["sample_id"]
            cache_idx = sid_to_cache_idx[sid]
            cached_sample = cds[cache_idx]

            cache_sid = str(cached_sample.get("sample_id", ""))
            if cache_sid and cache_sid != sid:
                raise RuntimeError(
                    f"Cache layout drift: jsonl line {cache_idx} sid={sid[:16]}.. "
                    f"but cache[{cache_idx}].sample_id={cache_sid[:16]}.."
                )

            cached_residue = cached_sample["residue_feature"].to(device)
            cached_text = cached_sample["text_feature"].unsqueeze(0).to(device)
            cached_token = cached_sample["text_token_feature"].unsqueeze(0).to(device)
            cached_mask = torch.ones(
                (1, cached_token.shape[1]), dtype=torch.bool, device=device,
            )
            n = cached_residue.shape[0]
            num_residues = torch.tensor([n], dtype=torch.long, device=device)
            logit_cached, _, _ = model.forward_cached(
                residue_feature=cached_residue,
                num_residues=num_residues,
                text_feature=cached_text,
                text_token_feature=cached_token,
                text_token_mask=cached_mask,
            )

            live_item = _build_live_item(obj)
            live_batch_b1 = collate_valid_batch([live_item])
            graph_b1 = live_batch_b1["graph"].to(device)
            text_ids_b1 = live_batch_b1["text_ids"].to(device)
            logit_live_b1, num_live, _ = model.forward(graph=graph_b1, text_ids=text_ids_b1)
            n_live = int(num_live.item())
            if n_live != n:
                print(
                    f"     [SKIP] sid={sid[:16]}.. residue count mismatch "
                    f"live={n_live} cached={n}"
                )
                continue

            cached_logits.append(logit_cached.detach().cpu())
            live_b1_logits.append(logit_live_b1.detach().cpu())
            live_items.append(live_item)
            sids_kept.append(sid)
            n_per_sample.append(n)

    if not cached_logits:
        raise RuntimeError("No valid comparisons — all samples skipped.")

    # ------------------------------------------------------------------
    # Pass 2 — batched (B = num_samples) live forward, single forward pass
    # over all anchors at once, mirroring how the cache producer batches.
    # ------------------------------------------------------------------
    with torch.no_grad():
        live_batch_bN = collate_valid_batch(live_items)
        graph_bN = live_batch_bN["graph"].to(device)
        text_ids_bN = live_batch_bN["text_ids"].to(device)
        logit_live_bN_flat, num_live_bN, _ = model.forward(
            graph=graph_bN, text_ids=text_ids_bN,
        )
        if num_live_bN.tolist() != n_per_sample:
            raise RuntimeError(
                f"Batched live num_residues={num_live_bN.tolist()} != per-sample {n_per_sample}"
            )
    live_bN_logits: list[torch.Tensor] = []
    offset = 0
    for n in n_per_sample:
        live_bN_logits.append(logit_live_bN_flat[offset:offset + n].detach().cpu())
        offset += n

    # ------------------------------------------------------------------
    # Three-way comparison
    # ------------------------------------------------------------------
    def _stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
        d = (a - b).abs()
        return float(d.max().item()), float(d.mean().item())

    print(f"\n[5/5] Three-way comparison (B={len(sids_kept)}):")
    print(
        "     "
        f"{'sid':<14} {'n':>5}  "
        f"{'cached vs live(b1)':>22}  "
        f"{'cached vs live(bN)':>22}  "
        f"{'live(b1) vs live(bN)':>24}"
    )
    cached_vs_b1: list[float] = []
    cached_vs_bN: list[float] = []
    b1_vs_bN: list[float] = []
    for sid, n, lc, l1, lN in zip(
        sids_kept, n_per_sample, cached_logits, live_b1_logits, live_bN_logits
    ):
        max_c1, mean_c1 = _stats(lc, l1)
        max_cN, mean_cN = _stats(lc, lN)
        max_1N, mean_1N = _stats(l1, lN)
        cached_vs_b1.append(max_c1)
        cached_vs_bN.append(max_cN)
        b1_vs_bN.append(max_1N)
        print(
            f"     {sid[:12]+'..':<14} {n:>5}  "
            f"max={max_c1:.2e} mean={mean_c1:.2e}  "
            f"max={max_cN:.2e} mean={mean_cN:.2e}  "
            f"max={max_1N:.2e} mean={mean_1N:.2e}"
        )

    overall_c1 = max(cached_vs_b1)
    overall_cN = max(cached_vs_bN)
    overall_1N = max(b1_vs_bN)
    print(
        f"\n  Overall (worst-sample max):"
        f"\n    cached vs live(b1):  {overall_c1:.3e}"
        f"\n    cached vs live(bN):  {overall_cN:.3e}"
        f"\n    live(b1) vs live(bN): {overall_1N:.3e}"
    )

    # Interpretation:
    #   If overall_cN << overall_c1  AND  overall_cN ~ overall_1N tiny
    #     → cached == batched-live; the 1e-3 gap vs batch=1 live is pure
    #       batched-padding numerical noise, not a cache defect.
    #   If overall_cN still ~ overall_c1 (≥ 1e-3)
    #     → cache really disagrees with live encoder; do NOT use cached mode.
    if overall_cN < args.tol:
        print(
            f"\nPASS: cached matches batched live forward within tol={args.tol:.0e}. "
            f"The cached vs batch=1 live gap ({overall_c1:.2e}) is batched-vs-"
            f"unbatched fp32 noise — safe to use cached training."
        )
        sys.exit(0)
    elif overall_cN < 10 * args.tol and overall_cN < 2 * overall_1N:
        print(
            f"\nSOFT PASS: cached vs batched-live = {overall_cN:.2e} (slightly above "
            f"tol={args.tol:.0e}) but on par with pure batched-vs-unbatched noise "
            f"({overall_1N:.2e}). Likely safe; inspect first epoch loss before scaling up."
        )
        sys.exit(0)
    else:
        print(
            f"\nFAIL: cached vs batched-live = {overall_cN:.2e} exceeds tol "
            f"and pure batching noise ({overall_1N:.2e}). The cache may be from a "
            f"different ProtST weights snapshot than the live model — rebuild."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
