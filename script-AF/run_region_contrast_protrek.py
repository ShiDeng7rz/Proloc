#!/usr/bin/env python3
"""
Region-level protein-text contrastive learning with the ProTrek_650M backbone.

ProTrek is a tri-modal model (sequence + structure + text). Here we ignore the
structure (foldseek) modality and only adapt the protein-sequence encoder
(ESM-2 650M) and the text encoder (PubMedBERT) from the ProTrek checkpoint.

The training loop, dataset, region-attention head, contrastive loss, and
sliding-window evaluation are all reused unchanged from
`run_region_contrast_hf.py` so that the experiment configuration matches
`region_contrast_protbert/` apples-to-apples.

ProTrek_650M.pt state-dict layout (verified from the released checkpoint):
    "0"                       -> temperature scalar (unused here)
    "1.model.esm.<...>"       -> EsmModel weights of esm2_t33_650M_UR50D
    "1.out.{weight,bias}"     -> ProTrek's 1280->1024 contrastive proj (unused)
    "2.model.<...>"           -> BertModel weights of PubMedBERT
    "2.out.{weight,bias}"     -> ProTrek's 768->1024 contrastive proj (unused)
    "3.<...>"                 -> foldseek structure encoder (ignored)

Usage (multi-GPU):
    conda run -n lps-protst --no-capture-output \\
        torchrun --nproc_per_node=4 script/run_region_contrast_protrek.py \\
            -c region_contrast_protrek/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchdrug import layers
from torchdrug.layers import functional

from protst import data as protst_data

from script.run_region_contrast_hf import (
    RegionContrastDataset,
    DiverseBatchSampler,
    collate_region_batch,
    TextEncoder,
    RegionTextContrastModel,
    load_config,
    set_seed,
    find_resume_checkpoint,
    build_optimizer,
    train_one_epoch,
    evaluate,
    setup_distributed,
    is_main_process,
)

logger = logging.getLogger(__name__)


# ============================= Protein Encoder =============================

class ProTrekESMEncoder(nn.Module):
    """ESM-2 650M protein encoder loaded from the ProTrek_650M checkpoint.

    Mirrors the design of `ProtBertLocalEncoder` in run_region_contrast_hf.py:
      - HuggingFace EsmModel as backbone (frozen by default)
      - random-init `residue_mlp` / `graph_mlp` projecting hidden=1280 -> output_dim=512
      - mean (or sum) readout over residues for graph-level feature

    The pretrained 1280->1024 `out` projection from ProTrek is intentionally
    *not* loaded: we attach our own trainable MLP head, identical to the
    region_contrast_protbert/region_contrast_prot_t5 setup.
    """

    last_hidden_dim = 1280

    def __init__(self, esm_config_dir: str, protrek_checkpoint: str | None = None,
                 output_dim: int = 512, num_mlp_layer: int = 2,
                 activation: str = "relu", readout: str = "mean",
                 use_proj: bool = True, ckpt_prefix: str = "1.model.esm."):
        super().__init__()
        from transformers import EsmConfig, EsmModel, EsmTokenizer

        config = EsmConfig.from_pretrained(esm_config_dir)
        self.model = EsmModel(config, add_pooling_layer=False)
        self.tokenizer = EsmTokenizer.from_pretrained(esm_config_dir)

        self.output_dim = output_dim if use_proj else self.last_hidden_dim
        self.use_proj = use_proj

        mapping = self._build_mapping()
        self.register_buffer("mapping", mapping)

        if readout == "mean":
            self.readout = layers.MeanReadout("residue")
        elif readout == "sum":
            self.readout = layers.SumReadout("residue")
        else:
            raise ValueError(f"Unknown readout: {readout}")

        self.graph_mlp = layers.MLP(
            self.last_hidden_dim,
            [self.last_hidden_dim] * (num_mlp_layer - 1) + [output_dim],
            activation=activation,
        )
        self.residue_mlp = layers.MLP(
            self.last_hidden_dim,
            [self.last_hidden_dim] * (num_mlp_layer - 1) + [output_dim],
            activation=activation,
        )

        if protrek_checkpoint:
            self._load_protrek_weights(protrek_checkpoint, ckpt_prefix)

    def _build_mapping(self) -> torch.Tensor:
        mapping = [0] * len(protst_data.Protein.id2residue_symbol)
        for i, token in protst_data.Protein.id2residue_symbol.items():
            mapping[i] = self.tokenizer._convert_token_to_id(token)
        return torch.tensor(mapping)

    def _load_protrek_weights(self, ckpt_path: str, prefix: str):
        ckpt = torch.load(os.path.expanduser(ckpt_path), map_location="cpu",
                          weights_only=False)
        sd = ckpt.get("model", ckpt)
        prot_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if not prot_sd:
            raise RuntimeError(
                f"No keys with prefix '{prefix}' in {ckpt_path}; checkpoint layout changed?"
            )
        # contrastive_head_dropping: ignore extra keys like 'pooler.*' etc.
        missing, unexpected = self.model.load_state_dict(prot_sd, strict=False)
        # 'pooler.*' missing is expected because we set add_pooling_layer=False.
        missing = [k for k in missing if not k.startswith("pooler.")]
        logger.info(
            "ProTrek protein-encoder weights: loaded=%d, missing=%d, unexpected=%d",
            len(prot_sd) - len(unexpected), len(missing), len(unexpected),
        )
        if missing:
            logger.warning("  missing keys (showing up to 5): %s", missing[:5])
        if unexpected:
            logger.warning("  unexpected keys (showing up to 5): %s", unexpected[:5])

    def forward(self, graph, input, all_loss=None, metric=None):
        input = graph.residue_type
        input = self.mapping[input]
        size = graph.num_residues
        size_ext = size
        device = self.mapping.device

        bos = torch.full((graph.batch_size,), self.tokenizer.cls_token_id,
                         dtype=torch.long, device=device)
        input, size_ext = functional._extend(bos, torch.ones_like(size_ext),
                                             input, size_ext)
        eos = torch.full((graph.batch_size,), self.tokenizer.eos_token_id,
                         dtype=torch.long, device=device)
        input, size_ext = functional._extend(input, size_ext, eos,
                                             torch.ones_like(size_ext))
        input_padded = functional.variadic_to_padded(
            input, size_ext, value=self.tokenizer.pad_token_id
        )[0]
        attention_mask = (input_padded != self.tokenizer.pad_token_id).long()

        backbone_frozen = not any(p.requires_grad for p in self.model.parameters())
        if backbone_frozen:
            with torch.no_grad():
                output = self.model(input_padded, attention_mask=attention_mask)
            residue_feature = output.last_hidden_state.detach()
        else:
            output = self.model(input_padded, attention_mask=attention_mask)
            residue_feature = output.last_hidden_state

        residue_feature = functional.padded_to_variadic(residue_feature, size_ext)
        starts = size_ext.cumsum(0) - size_ext + 1   # skip [CLS]
        ends = starts + size                          # exclude [EOS]
        mask = functional.multi_slice_mask(starts, ends, len(residue_feature))
        residue_feature = residue_feature[mask]

        graph_feature = self.readout(graph, residue_feature)

        if self.use_proj:
            graph_feature = self.graph_mlp(graph_feature)
            residue_feature = self.residue_mlp(residue_feature)

        return {
            "graph_feature": graph_feature,
            "residue_feature": residue_feature,
        }


# ============================= Build & Load ================================

def _load_protrek_text_weights(text_encoder: TextEncoder, ckpt_path: str,
                               prefix: str = "2.model."):
    """Load PubMedBERT BertModel weights from ProTrek checkpoint into text_encoder.bert."""
    ckpt = torch.load(os.path.expanduser(ckpt_path), map_location="cpu",
                      weights_only=False)
    sd = ckpt.get("model", ckpt)
    text_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    if not text_sd:
        raise RuntimeError(
            f"No keys with prefix '{prefix}' in {ckpt_path}; checkpoint layout changed?"
        )
    missing, unexpected = text_encoder.bert.load_state_dict(text_sd, strict=False)
    logger.info(
        "ProTrek text-encoder weights: loaded=%d, missing=%d, unexpected=%d",
        len(text_sd) - len(unexpected), len(missing), len(unexpected),
    )
    if missing:
        logger.warning("  missing keys (showing up to 5): %s", missing[:5])
    if unexpected:
        logger.warning("  unexpected keys (showing up to 5): %s", unexpected[:5])


def build_model(cfg, device):
    pm_cfg = cfg.protein_model

    protein_model = ProTrekESMEncoder(
        esm_config_dir=os.path.expanduser(pm_cfg.esm_config_dir),
        protrek_checkpoint=os.path.expanduser(cfg.protrek_checkpoint)
            if cfg.get("protrek_checkpoint") else None,
        output_dim=pm_cfg.get("output_dim", 512),
        num_mlp_layer=pm_cfg.get("num_mlp_layer", 2),
        activation=pm_cfg.get("activation", "relu"),
        readout=pm_cfg.get("readout", "mean"),
        use_proj=pm_cfg.get("use_proj", True),
        ckpt_prefix=pm_cfg.get("ckpt_prefix", "1.model.esm."),
    )

    text_encoder = TextEncoder(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )

    model = RegionTextContrastModel(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        num_attn_heads=cfg.get("num_attn_heads", 4),
    )

    if cfg.get("protrek_checkpoint"):
        _load_protrek_text_weights(
            model.text_encoder,
            cfg.protrek_checkpoint,
            prefix=cfg.get("text_ckpt_prefix", "2.model."),
        )

    if cfg.get("freeze_protein_encoder", False):
        for name, p in model.protein_model.named_parameters():
            if "residue_mlp" not in name and "graph_mlp" not in name:
                p.requires_grad = False
        logger.info("Frozen protein encoder backbone, residue_mlp/graph_mlp stay trainable")

    if cfg.get("freeze_text_encoder", False):
        for name, p in model.text_encoder.bert.named_parameters():
            p.requires_grad = False
        logger.info("Frozen text encoder (PubMedBERT backbone), text_mlp stays trainable")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("Trainable: %.2fM / %.2fM (%.1f%%)",
                trainable / 1e6, total / 1e6, 100 * trainable / total)

    return model.to(device)


# ============================= Main ========================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest validated checkpoint in output_dir")
    return parser.parse_args()


def main():
    args = parse_args()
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

    # --- Model ---
    model = build_model(cfg, device)
    tokenizer = model.text_encoder.tokenizer
    if is_main_process():
        logger.info("Model: %.1fM params", sum(p.numel() for p in model.parameters()) / 1e6)

    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        raw_model = model.module
    else:
        raw_model = model

    # --- Data ---
    train_ds = RegionContrastDataset(
        cfg.data.train_file, cfg.data.get("max_seq_len", 1024),
        tokenizer, cfg.data.get("max_text_length", 128),
        max_samples=cfg.data.get("max_train_samples", 0),
    )
    val_ds = None
    if cfg.data.get("valid_file"):
        val_ds = RegionContrastDataset(
            cfg.data.valid_file, cfg.data.get("max_seq_len", 1024),
            tokenizer, cfg.data.get("max_text_length", 128),
        )

    if cfg.data.get("use_all_data", False):
        if distributed:
            train_sampler_dist = DistributedSampler(train_ds, shuffle=True)
        else:
            train_sampler_dist = None
        train_loader = DataLoader(
            train_ds, batch_size=cfg.data.batch_size,
            shuffle=(train_sampler_dist is None),
            sampler=train_sampler_dist,
            num_workers=cfg.data.get("num_workers", 4),
            collate_fn=collate_region_batch, drop_last=True, pin_memory=True,
        )
    else:
        samples_per_text = cfg.data.get("samples_per_text", 5)
        train_sampler_custom = DiverseBatchSampler(
            train_ds,
            batch_size=cfg.data.batch_size,
            samples_per_text=samples_per_text,
            drop_last=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler_custom,
            num_workers=cfg.data.get("num_workers", 4),
            collate_fn=collate_region_batch,
            pin_memory=True,
        )
        train_sampler_dist = None
        if is_main_process():
            logger.info("Train: %d texts x %d samples/text = ~%d samples/epoch, %d batches",
                        train_ds.num_function_texts, samples_per_text,
                        len(train_sampler_custom) * cfg.data.batch_size,
                        len(train_sampler_custom))

    val_loader = None
    if val_ds:
        val_loader = DataLoader(
            val_ds, batch_size=cfg.data.get("val_batch_size", cfg.data.batch_size),
            shuffle=False, num_workers=cfg.data.get("num_workers", 4),
            collate_fn=collate_region_batch, drop_last=False, pin_memory=True,
        )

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

    # --- Sliding window eval setup ---
    sw_cfg = cfg.get("sliding_window_eval", {})
    sw_enabled = sw_cfg.get("enabled", False)
    sw_max_samples = sw_cfg.get("max_samples", 500)
    sw_stride = sw_cfg.get("stride", 0)
    sw_stride_ratio = sw_cfg.get("stride_ratio", 0.2)
    sw_topk = sw_cfg.get("topk", 10)
    sw_step_size = sw_cfg.get("window_step", 30)
    sw_max_window = sw_cfg.get("max_window", 400)
    sw_window_sizes = list(range(sw_step_size, sw_max_window + 1, sw_step_size))

    sw_valid_records = None
    sw_eval_dir = output_dir / "eval_results"
    if sw_enabled and is_main_process():
        sw_eval_dir.mkdir(parents=True, exist_ok=True)
        from script.eval_sliding_window import load_valid_data
        valid_file = cfg.data.get("valid_file")
        if valid_file:
            sw_valid_records = load_valid_data(
                valid_file, max_seq_len=cfg.data.get("max_seq_len", 1024),
                max_samples=sw_max_samples,
            )
            logger.info("SW eval: %d samples, windows=%s, stride=%d, topk=%d",
                        len(sw_valid_records), sw_window_sizes, sw_stride, sw_topk)

    def run_sw_eval(ckpt_path: str, ckpt_name: str):
        if sw_valid_records is None:
            return
        from script.eval_sliding_window import evaluate_sample, aggregate_metrics
        results = []
        for rec in sw_valid_records:
            r = evaluate_sample(raw_model, rec, device, sw_window_sizes, sw_stride,
                                sw_topk, stride_ratio=sw_stride_ratio)
            if r is not None:
                results.append(r)
        if not results:
            return
        metrics = aggregate_metrics(results, sw_topk)
        logger.info("  SW eval %s: top1_iou=%.4f  best_iou_top%d=%.4f  hit@%d=%.4f",
                    ckpt_name, metrics["top1_iou_mean"],
                    sw_topk, metrics[f"best_iou_in_top{sw_topk}_mean"],
                    sw_topk, metrics[f"hit_at_{sw_topk}"])
        import json as _json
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
        with open(sw_eval_dir / f"{ckpt_name}.json", "w") as f:
            _json.dump({
                "checkpoint": ckpt_path, "name": ckpt_name,
                "metrics": {
                    k: float(v) if isinstance(v, (float, np.floating)) else int(v)
                    for k, v in metrics.items()
                },
                "per_sample": per_sample,
            }, f, indent=2, ensure_ascii=False)

    # --- Train ---
    save_every_steps = cfg.train.get("save_every_steps", 0)
    start_epoch = resume_epoch if resume_epoch > 0 else 1

    for epoch in range(start_epoch, cfg.train.num_epoch + 1):
        if train_sampler_dist is not None:
            train_sampler_dist.set_epoch(epoch)

        epoch_start_step = resume_step if epoch == resume_epoch else 0

        t0 = time.time()
        train_loss = train_one_epoch(
            model, raw_model, train_loader, optimizer, epoch, cfg, device,
            output_dir, save_every_steps,
            sw_eval_fn=run_sw_eval if (sw_enabled and is_main_process()) else None,
            start_step=epoch_start_step,
        )
        if is_main_process():
            logger.info("Epoch %d  train_loss=%.4f  %.1fs",
                        epoch, train_loss, time.time() - t0)

        if is_main_process():
            ckpt_name = f"ckpt_epoch_{epoch}"
            torch.save({"epoch": epoch, "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict()},
                       output_dir / f"{ckpt_name}.pth")

            if sw_enabled:
                raw_model.eval()
                run_sw_eval(str(output_dir / f"{ckpt_name}.pth"), ckpt_name)

    if is_main_process():
        torch.save({"epoch": cfg.train.num_epoch, "model": raw_model.state_dict()},
                   output_dir / "final_model.pth")
        logger.info("Done.")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
