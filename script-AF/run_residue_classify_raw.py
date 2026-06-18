#!/usr/bin/env python3
"""
Residue-classify training with RAW encoders + distributed metric-based valid eval.

Differences from `run_residue_classify.py`:
  1. RAW encoder build (`build_model_raw`):
        - protein: raw ESM-2-650M (no ProtST overlay)
        - text:    raw PubMedBERT loaded from `cfg.raw_text_model_path`
        - protst_checkpoint deliberately ignored
  2. RAW eval at every checkpoint save uses
        `metrics.build_sample_prediction` (decode top-K contiguous high-prob
        intervals from the per-residue probabilities)
        on `cfg.data.valid_file` (default = valid_5k.jsonl.gz, ~5K samples).
        All ranks participate (samples are sharded), results are gathered to
        rank 0 which writes one JSON per ckpt under `output_dir/eval_results/`.
  3. The original `run_residue_classify.train_one_epoch` is *not* reused —
        we need to insert `dist.barrier` calls around the eval block so all
        ranks join the distributed eval together.

Reuses (no re-implementation):
  - ResidueClassifyModel + FiLMInteraction
  - masked_bce_with_auto_pos_weight + soft_iou_loss
  - RegionContrastDataset (training set) + collate_residue_batch
  - find_resume_checkpoint, load_config, set_seed, TextEncoder

Output JSON schema mirrors `residue_classify_esm2_protst/test_one.py` so that
`aggregate_test.py` works on the eval_results/ directory unchanged.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

_REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.abspath(_REPO_ROOT))

from torchdrug import core  # noqa: E402

from protst import data as protst_data  # noqa: E402
from protst import model as protst_model  # noqa: F401, E402  -- registers PretrainESM

from script.run_residue_classify import (  # noqa: E402
    ResidueClassifyModel,
    masked_bce_with_auto_pos_weight,
    soft_iou_loss,
    collate_residue_batch,
    build_optimizer,
    setup_distributed,
    is_main_process,
)
from script.run_region_contrast import (  # noqa: E402
    TextEncoder,
    RegionContrastDataset,
    load_config,
    set_seed,
    find_resume_checkpoint,
)

# Eval helpers from the per-folder metrics.py (raw folder)
_RAW_DIR = os.path.join(_REPO_ROOT, "residue_classify_esm2_raw")
sys.path.insert(0, os.path.abspath(_RAW_DIR))
from metrics import (  # noqa: E402
    build_sample_prediction,
    compute_binary_auroc,
    compute_binary_f1,
)

logger = logging.getLogger(__name__)


# ============================== Build (RAW) =================================

def build_model_raw(cfg, device):
    """RAW variant: raw ESM-2 + raw PubMedBERT, both frozen.

    Only the FiLM interaction head + classify MLP are trainable.
    """
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)
    text_encoder = TextEncoder(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )
    model = ResidueClassifyModel(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        interaction=cfg.get("interaction", "film"),
    )

    raw_path = cfg.get("raw_text_model_path")
    if raw_path:
        raw_path = os.path.expanduser(raw_path)
        sft_path = os.path.join(raw_path, "model.safetensors")
        if os.path.exists(sft_path):
            from safetensors.torch import load_file as _load_sft
            state = _load_sft(sft_path)
        else:
            bin_path = os.path.join(raw_path, "pytorch_model.bin")
            state = torch.load(bin_path, map_location="cpu")
        missing, unexpected = model.text_encoder.bert.load_state_dict(
            state, strict=False
        )
        logger.info(
            "Loaded RAW PubMedBERT from %s: missing=%d unexpected=%d",
            raw_path, len(missing), len(unexpected),
        )
    else:
        logger.warning(
            "raw_text_model_path is unset; text encoder is randomly initialized!"
        )

    if cfg.get("protst_checkpoint"):
        logger.warning(
            "protst_checkpoint=%s set in config but IGNORED in raw mode",
            cfg.get("protst_checkpoint"),
        )

    for p in model.protein_model.parameters():
        p.requires_grad = False
    for p in model.text_encoder.parameters():
        p.requires_grad = False
    logger.info("Frozen: protein_model, text_encoder (all params) [RAW encoders]")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "Trainable: %.3fM / %.2fM (%.2f%%)  [interaction=%s]  RAW",
        trainable / 1e6, total / 1e6, 100 * trainable / total,
        cfg.get("interaction", "film"),
    )
    return model.to(device)


# ============================== Valid Dataset ===============================

class ResidueValidDataset(Dataset):
    """Loads valid_*.jsonl.gz keeping per-sample metadata required by metrics.py.

    Identical truncation logic to the training dataset (region-centered window).
    """

    META_FIELDS = ("sample_id", "protein_id", "interpro_id", "kind", "site_type")

    def __init__(self, jsonl_gz_path, max_seq_len, text_tokenizer,
                 max_text_length, max_samples=0, seed=42):
        super().__init__()
        self.text_tokenizer = text_tokenizer
        self.max_text_length = max_text_length

        records = []
        with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seq = rec["full_sequence"]
                start = int(rec["start"]) - 1
                end = int(rec["end"])

                if len(seq) > max_seq_len:
                    region_center = (start + end) // 2
                    half = max_seq_len // 2
                    win_start = max(0, region_center - half)
                    win_end = win_start + max_seq_len
                    if win_end > len(seq):
                        win_end = len(seq)
                        win_start = max(0, win_end - max_seq_len)
                    start = start - win_start
                    end = end - win_start
                    seq = seq[win_start:win_end]
                    start = max(0, min(start, len(seq)))
                    end = max(start + 1, min(end, len(seq)))

                records.append({
                    "sequence": seq,
                    "start": start,
                    "end": end,
                    "function_text": rec["function_text"],
                    **{k: rec.get(k, "") for k in self.META_FIELDS},
                })

        if 0 < max_samples < len(records):
            rng = random.Random(seed)
            rng.shuffle(records)
            records = records[:max_samples]

        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        protein = protst_data.Protein.from_sequence(
            rec["sequence"], atom_feature=None, bond_feature=None,
        )
        text_ids = torch.tensor(
            self.text_tokenizer.encode(
                rec["function_text"],
                max_length=self.max_text_length,
                truncation=True,
                add_special_tokens=False,
            ),
            dtype=torch.long,
        )
        return {"protein": protein, "text_ids": text_ids, "meta": rec}


def collate_valid_batch(batch):
    proteins = [item["protein"] for item in batch]
    packed = protst_data.Protein.pack(proteins)
    text_list = [item["text_ids"] for item in batch]
    max_len = max(t.shape[0] for t in text_list)
    padded = torch.zeros(len(text_list), max_len, dtype=torch.long)
    for i, t in enumerate(text_list):
        padded[i, :t.shape[0]] = t
    metas = [item["meta"] for item in batch]
    return {"graph": packed, "text_ids": padded, "metas": metas}


# ============================== Distributed eval ============================

_SAMPLE_SUMMARY_FIELDS = (
    "sample_id", "protein_id", "interpro_id", "kind", "site_type",
    "sequence_length", "gold_span", "predicted_span",
    "top1_iou", "hit_at_1", "hit_at_k", "hit_at_k_overlap",
    "hit_at_k_iou_0_7", "best_iou_at_k", "topk_avg_iou",
    "positive_mean_score", "background_mean_score",
)


def _sp_summary_dict(sp):
    return {f: getattr(sp, f) for f in _SAMPLE_SUMMARY_FIELDS}


def _mean(records, field, default=0.0):
    if not records:
        return default
    return sum(r[field] for r in records) / len(records)


def aggregate_eval_metrics(per_sample, flat_logits, flat_targets, threshold):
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

    return out


def run_metric_eval_distributed(
    model, raw_model, valid_ds, eval_loader_factory,
    ckpt_path, ckpt_name, eval_cfg, eval_dir, device,
    rank, world_size, distributed,
):
    """Distributed metric-based eval. Every rank processes its slice and
    rank 0 gathers + aggregates + writes JSON."""
    if rank == 0:
        logger.info("[eval] %s: %d samples, %d ranks", ckpt_name, len(valid_ds), world_size)

    indices = list(range(rank, len(valid_ds), world_size))
    subset = Subset(valid_ds, indices)
    loader = eval_loader_factory(subset)

    sample_dicts_local = []
    flat_logits_chunks = []
    flat_targets_chunks = []

    t0 = time.time()
    with torch.no_grad():
        pbar = tqdm(loader, desc=f"  eval {ckpt_name}[r{rank}]", ncols=120,
                    disable=rank != 0)
        for batch in pbar:
            graph = batch["graph"].to(device)
            text_ids = batch["text_ids"].to(device)
            logit, num_residues = raw_model(graph=graph, text_ids=text_ids)

            offset = 0
            for i, n in enumerate(num_residues.tolist()):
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
                    top_k=eval_cfg["top_k"],
                    threshold=eval_cfg["threshold"],
                    smoothing_kernel_size=eval_cfg["smoothing"],
                )
                sample_dicts_local.append(_sp_summary_dict(sp))

                flat_logits_chunks.append(sample_logits.float().cpu())
                target = torch.zeros(n, dtype=torch.float)
                target[gold_start:gold_end] = 1.0
                flat_targets_chunks.append(target)
                offset += n
        pbar.close()

    flat_logits_local = (torch.cat(flat_logits_chunks)
                         if flat_logits_chunks else torch.empty(0))
    flat_targets_local = (torch.cat(flat_targets_chunks)
                          if flat_targets_chunks else torch.empty(0))

    if distributed:
        gathered_preds = [None] * world_size if rank == 0 else None
        dist.gather_object(sample_dicts_local, gathered_preds, dst=0)
        gathered_logits = [None] * world_size if rank == 0 else None
        dist.gather_object(flat_logits_local, gathered_logits, dst=0)
        gathered_targets = [None] * world_size if rank == 0 else None
        dist.gather_object(flat_targets_local, gathered_targets, dst=0)
        if rank == 0:
            all_dicts = []
            for chunk in gathered_preds:
                all_dicts.extend(chunk)
            all_logits = torch.cat([t for t in gathered_logits])
            all_targets = torch.cat([t for t in gathered_targets])
        else:
            return
    else:
        all_dicts = sample_dicts_local
        all_logits = flat_logits_local
        all_targets = flat_targets_local

    metrics = aggregate_eval_metrics(
        all_dicts, all_logits, all_targets,
        threshold=eval_cfg["threshold"],
    )
    elapsed = time.time() - t0

    out_json = eval_dir / f"{ckpt_name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({
            "checkpoint": ckpt_path,
            "name": ckpt_name,
            "config": eval_cfg,
            "n_samples": len(all_dicts),
            "metrics": metrics,
            "elapsed_seconds": elapsed,
            "per_sample": all_dicts,
        }, f, indent=2, ensure_ascii=False)

    logger.info(
        "  eval %s: patch_iou=%.4f  hit@1=%.4f  hit@k=%.4f  best_iou@k=%.4f  auroc=%.4f  f1=%.4f  (%.1fs)",
        ckpt_name, metrics["patch_iou"], metrics["hit_at_1"], metrics["hit_at_k"],
        metrics["best_iou_at_k"], metrics["residue_auroc"], metrics["residue_f1"],
        elapsed,
    )


# ============================== Train one epoch =============================

def train_one_epoch_with_metric_eval(
    model, raw_model, loader, optimizer, epoch, cfg, device,
    output_dir, save_every_steps, eval_fn=None, start_step=0,
    aux_iou_weight=0.0,
):
    """Like run_residue_classify.train_one_epoch but the save+eval block is
    distributed-aware: rank 0 saves the ckpt, then ALL ranks call eval_fn."""
    model.train()
    raw_model.protein_model.eval()
    raw_model.text_encoder.eval()

    total_loss = 0.0
    total_bce = 0.0
    total_iou = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} train", ncols=120,
                disable=not is_main_process())

    for step, batch in enumerate(pbar):
        if step < start_step:
            continue
        optimizer.zero_grad()

        graph = batch["graph"].to(device)
        text_ids = batch["text_ids"].to(device)
        region_mask_flat = batch["region_mask_flat"].to(device)

        logit, num_residues = model(graph=graph, text_ids=text_ids)
        bce = masked_bce_with_auto_pos_weight(logit, region_mask_flat)

        loss = bce
        iou_val = torch.tensor(0.0, device=device)
        if aux_iou_weight > 0:
            iou_val = soft_iou_loss(logit, region_mask_flat, num_residues)
            loss = loss + aux_iou_weight * iou_val

        loss.backward()
        if cfg.get("max_grad_norm", 0) > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
        optimizer.step()

        bs = graph.batch_size
        total_loss += loss.item() * bs
        total_bce += bce.item() * bs
        total_iou += iou_val.item() * bs
        total_samples += bs

        with torch.no_grad():
            pred = (torch.sigmoid(logit) > 0.5).float()
            acc = (pred == region_mask_flat).float().mean().item()
            pos_rate = region_mask_flat.mean().item()

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            bce=f"{bce.item():.4f}",
            iou=f"{iou_val.item():.4f}",
            acc=f"{acc:.3f}",
            p=f"{pos_rate:.2f}",
        )

        if save_every_steps > 0 and (step + 1) % save_every_steps == 0:
            ckpt_name = f"ckpt_ep{epoch}_step{step + 1}"
            ckpt_path = output_dir / f"{ckpt_name}.pth"

            if is_main_process():
                torch.save({"epoch": epoch, "step": step + 1,
                            "model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict()}, ckpt_path)
                logger.info("Saved %s  (loss=%.4f  bce=%.4f)",
                            ckpt_name, loss.item(), bce.item())

            if dist.is_initialized():
                dist.barrier()

            if eval_fn is not None:
                model.eval()
                raw_model.eval()
                eval_fn(str(ckpt_path), ckpt_name)
                model.train()
                raw_model.protein_model.eval()
                raw_model.text_encoder.eval()

            if dist.is_initialized():
                dist.barrier()

    pbar.close()
    n = max(total_samples, 1)
    return total_loss / n, total_bce / n, total_iou / n


# ============================== Main ========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    local_rank, rank, world_size, distributed = setup_distributed()
    set_seed(args.seed + rank)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    if not is_main_process():
        logging.getLogger().setLevel(logging.WARNING)

    output_dir = Path(cfg.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process():
        logger.info("Output: %s", output_dir)
        logger.info("Distributed: %s, world_size: %d", distributed, world_size)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # --- Model (RAW) ---
    model = build_model_raw(cfg, device)
    tokenizer = model.text_encoder.tokenizer
    if is_main_process():
        logger.info("Model: %.1fM params",
                    sum(p.numel() for p in model.parameters()) / 1e6)

    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        raw_model = model.module
    else:
        raw_model = model

    # --- Train data ---
    train_ds = RegionContrastDataset(
        cfg.data.train_file, cfg.data.get("max_seq_len", 1022),
        tokenizer, cfg.data.get("max_text_length", 128),
        max_samples=cfg.data.get("max_train_samples", 0),
    )
    train_sampler = DistributedSampler(train_ds, shuffle=True) if distributed else None
    train_loader = DataLoader(
        train_ds, batch_size=cfg.data.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg.data.get("num_workers", 4),
        collate_fn=collate_residue_batch, drop_last=True, pin_memory=True,
    )
    if is_main_process():
        logger.info("Train: %d samples, %d batches/rank, %d GPUs (effective batch=%d)",
                    len(train_ds), len(train_loader), world_size,
                    cfg.data.batch_size * world_size)

    # --- Optimizer ---
    optimizer = build_optimizer(raw_model, cfg)

    # --- Resume ---
    resume_epoch, resume_step = 0, 0
    if args.resume:
        ckpt_path, resume_epoch, resume_step = find_resume_checkpoint(output_dir)
        if ckpt_path is not None:
            ckpt_data = torch.load(ckpt_path, map_location=device, weights_only=False)
            raw_model.load_state_dict(ckpt_data["model"])
            if "optimizer" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer"])
            logger.info("Resume: loaded %s (epoch=%d, step=%d)",
                        ckpt_path.name, resume_epoch, resume_step)
            del ckpt_data
        else:
            logger.info("Resume: no validated checkpoint; training from scratch")

    # --- Metric eval setup ---
    me_cfg = cfg.get("metric_eval", {})
    me_enabled = me_cfg.get("enabled", True)
    eval_top_k = int(me_cfg.get("top_k", 10))
    eval_threshold = float(me_cfg.get("threshold", 0.5))
    eval_smoothing = int(me_cfg.get("smoothing", 9))
    eval_max_samples = int(me_cfg.get("max_samples", 0))      # 0 = use all rows in valid_file
    eval_batch_size = int(me_cfg.get("batch_size", cfg.data.get("val_batch_size", 16)))
    eval_num_workers = int(me_cfg.get("num_workers", 2))

    eval_dir = output_dir / "eval_results"
    if is_main_process():
        eval_dir.mkdir(parents=True, exist_ok=True)

    valid_ds = None
    if me_enabled:
        valid_file = cfg.data.get("valid_file")
        if valid_file:
            valid_ds = ResidueValidDataset(
                valid_file,
                max_seq_len=cfg.data.get("max_seq_len", 1022),
                text_tokenizer=tokenizer,
                max_text_length=cfg.data.get("max_text_length", 128),
                max_samples=eval_max_samples,
                seed=args.seed,
            )
            if is_main_process():
                logger.info(
                    "Metric eval: %d samples, top_k=%d, threshold=%.2f, smoothing=%d",
                    len(valid_ds), eval_top_k, eval_threshold, eval_smoothing,
                )

    eval_runtime_cfg = {
        "top_k": eval_top_k,
        "threshold": eval_threshold,
        "smoothing": eval_smoothing,
        "max_samples": eval_max_samples,
        "batch_size": eval_batch_size,
    }

    def _eval_loader_factory(subset):
        return DataLoader(
            subset, batch_size=eval_batch_size, shuffle=False,
            num_workers=eval_num_workers, collate_fn=collate_valid_batch,
            pin_memory=True,
        )

    def run_metric_eval(ckpt_path: str, ckpt_name: str):
        if valid_ds is None:
            return
        run_metric_eval_distributed(
            model=model, raw_model=raw_model, valid_ds=valid_ds,
            eval_loader_factory=_eval_loader_factory,
            ckpt_path=ckpt_path, ckpt_name=ckpt_name,
            eval_cfg=eval_runtime_cfg, eval_dir=eval_dir, device=device,
            rank=rank, world_size=world_size, distributed=distributed,
        )

    # --- Train loop ---
    save_every_steps = cfg.train.get("save_every_steps", 0)
    aux_iou_weight = float(cfg.get("aux_iou_weight", 0.0))
    start_epoch = resume_epoch if resume_epoch > 0 else 1

    for epoch in range(start_epoch, cfg.train.num_epoch + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        epoch_start_step = resume_step if epoch == resume_epoch else 0

        t0 = time.time()
        train_loss, train_bce, train_iou = train_one_epoch_with_metric_eval(
            model, raw_model, train_loader, optimizer, epoch, cfg, device,
            output_dir, save_every_steps,
            eval_fn=run_metric_eval if me_enabled else None,
            start_step=epoch_start_step,
            aux_iou_weight=aux_iou_weight,
        )
        if is_main_process():
            logger.info("Epoch %d  loss=%.4f  bce=%.4f  iou=%.4f  %.1fs",
                        epoch, train_loss, train_bce, train_iou, time.time() - t0)
            ckpt_name = f"ckpt_epoch_{epoch}"
            ckpt_path = output_dir / f"{ckpt_name}.pth"
            torch.save({"epoch": epoch,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict()}, ckpt_path)

        if dist.is_initialized():
            dist.barrier()

        if me_enabled:
            ckpt_path = output_dir / f"ckpt_epoch_{epoch}.pth"
            ckpt_name = f"ckpt_epoch_{epoch}"
            model.eval()
            raw_model.eval()
            run_metric_eval(str(ckpt_path), ckpt_name)
            model.train()
            raw_model.protein_model.eval()
            raw_model.text_encoder.eval()

        if dist.is_initialized():
            dist.barrier()

    if is_main_process():
        torch.save({"epoch": cfg.train.num_epoch, "model": raw_model.state_dict()},
                   output_dir / "final_model.pth")
        logger.info("Done.")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
