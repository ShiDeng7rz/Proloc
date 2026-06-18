#!/usr/bin/env python3
"""
Region-level protein-text contrastive learning built on ProtST.

Pipeline:
  1. ESM-2 encodes full protein -> per-residue features [all_residues, 512]
  2. Select residues in [start, end), mean-pool -> region_feature [B, 512]
  3. PubMedBERT encodes function_text -> text_feature [B, 512]
  4. CLIP-style contrastive loss with same-function-text negative masking

All weights (ESM-2, PubMedBERT, MLPs) are loaded from protst_esm2.pth.
No internet connection needed.

Usage:
    conda run -n lps-protst python script/run_region_contrast.py \
        --config config/region_contrast/region_contrast_esm2.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import yaml
from easydict import EasyDict
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

# ---------------------------------------------------------------------------
# ProtST / torchdrug
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from torchdrug import core, layers
from torchdrug.layers import functional
from torch_scatter import scatter_mean

from protst import data as protst_data
from protst import model as protst_model  # registers PretrainESM etc.

# ---------------------------------------------------------------------------
# HuggingFace (for rebuilding PubMedBERT from checkpoint)
# ---------------------------------------------------------------------------
from transformers import BertModel, BertTokenizer, BertConfig

logger = logging.getLogger(__name__)


# ============================= Config ======================================

def load_config(path: str) -> EasyDict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return EasyDict(cfg)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest validated checkpoint in output_dir")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_resume_checkpoint(output_dir: Path):
    """Find latest checkpoint that has completed validation (has eval_results json).
    If the newest checkpoint hasn't been validated, fall back to the previous one that has.
    Returns (ckpt_path, epoch, step) or (None, 0, 0) if nothing found.
    """
    import re
    eval_dir = output_dir / "eval_results"

    # Collect all checkpoints sorted by (epoch, step) descending
    ckpts = []
    for f in sorted(output_dir.glob("ckpt_*.pth")):
        # Match mid-epoch: ckpt_ep{E}_step{S}.pth
        m = re.match(r"ckpt_ep(\d+)_step(\d+)\.pth", f.name)
        if m:
            ckpts.append((int(m.group(1)), int(m.group(2)), f))
            continue
        # Match end-of-epoch: ckpt_epoch_{E}.pth
        m = re.match(r"ckpt_epoch_(\d+)\.pth", f.name)
        if m:
            ckpts.append((int(m.group(1)), 0, f))  # step=0 means full epoch done

    # Sort descending by (epoch, step)
    ckpts.sort(key=lambda x: (x[0], x[1]), reverse=True)

    for epoch, step, ckpt_path in ckpts:
        ckpt_stem = ckpt_path.stem  # e.g. ckpt_ep1_step100
        eval_json = eval_dir / f"{ckpt_stem}.json"
        if eval_json.exists():
            logger.info("Resume: found validated checkpoint %s", ckpt_path.name)
            return ckpt_path, epoch, step
        else:
            logger.info("Resume: skipping %s (no validation results)", ckpt_path.name)

    return None, 0, 0


# ============================= Dataset =====================================

class RegionContrastDataset(Dataset):
    """
    Stores all samples grouped by function_text.
    Supports index-based access for use with DiverseBatchSampler.
    """

    def __init__(self, jsonl_gz_path: str, max_seq_len: int = 1024,
                 text_tokenizer=None, max_text_length: int = 128,
                 max_samples: int = 0):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.text_tokenizer = text_tokenizer
        self.max_text_length = max_text_length

        func2id: dict[str, int] = {}
        all_records = []

        with gzip.open(jsonl_gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seq = rec["full_sequence"]
                start = int(rec["start"]) - 1
                end = int(rec["end"])
                ft = rec["function_text"]

                if ft not in func2id:
                    func2id[ft] = len(func2id)
                ft_id = func2id[ft]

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

                all_records.append({
                    "sequence": seq,
                    "start": start,
                    "end": end,
                    "function_text": ft,
                    "function_text_id": ft_id,
                })

        # Subsample if requested
        if 0 < max_samples < len(all_records):
            random.shuffle(all_records)
            all_records = all_records[:max_samples]
            logger.info("Subsampled to %d / %d samples", max_samples, len(all_records) + (len(all_records) - max_samples))

        self.records = all_records
        # Rebuild group_by_ft after subsampling
        self.group_by_ft: dict[int, list[int]] = {}
        for idx, rec in enumerate(self.records):
            self.group_by_ft.setdefault(rec["function_text_id"], []).append(idx)

        self.num_function_texts = len(func2id)
        self.ft_ids = sorted(self.group_by_ft.keys())
        logger.info("Loaded %d samples, %d unique function_texts from %s",
                     len(self.records), self.num_function_texts, jsonl_gz_path)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        protein = protst_data.Protein.from_sequence(
            rec["sequence"], atom_feature=None, bond_feature=None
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
        return {
            "protein": protein,
            "start": rec["start"],
            "end": rec["end"],
            "text_ids": text_ids,
            "function_text_id": rec["function_text_id"],
        }


class DiverseBatchSampler:
    """
    Custom batch sampler that guarantees every sample in a batch has a
    **different** function_text.

    Each epoch:
      1. For each function_text, randomly pick one representative sample.
         -> 1647 samples (one per text)
      2. Shuffle these 1647 samples.
      3. Yield consecutive batches of size `batch_size`.
         Each batch has all different function_texts by construction.

    Over multiple epochs, different representatives are chosen each time
    -> dynamic negative sampling.

    Set `samples_per_text` > 1 to pick multiple representatives per text
    per epoch (they'll still end up in different batches).
    """

    def __init__(self, dataset: RegionContrastDataset, batch_size: int,
                 samples_per_text: int = 1, drop_last: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.samples_per_text = samples_per_text
        self.drop_last = drop_last

    def __iter__(self):
        # For each function_text, randomly pick `samples_per_text` representatives
        # Organize as rounds: round k picks the k-th representative per text
        # Within one round, every sample has a unique function_text
        # -> batches cut from a single round are guaranteed all-unique
        ft_ids_shuffled = self.dataset.ft_ids[:]
        all_indices = []

        for k in range(self.samples_per_text):
            round_indices = []
            for ft_id in ft_ids_shuffled:
                pool = self.dataset.group_by_ft[ft_id]
                if k < len(pool):
                    round_indices.append(random.choice(pool))
            random.shuffle(round_indices)
            all_indices.extend(round_indices)

        # Yield batches
        batch = []
        for idx in all_indices:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self):
        total = sum(
            min(self.samples_per_text, len(self.dataset.group_by_ft[ft_id]))
            for ft_id in self.dataset.ft_ids
        )
        if self.drop_last:
            return total // self.batch_size
        return (total + self.batch_size - 1) // self.batch_size


def collate_region_batch(batch: list[dict]):
    proteins = [item["protein"] for item in batch]
    packed_protein = protst_data.Protein.pack(proteins)

    starts = torch.tensor([item["start"] for item in batch], dtype=torch.long)
    ends = torch.tensor([item["end"] for item in batch], dtype=torch.long)
    ft_ids = torch.tensor([item["function_text_id"] for item in batch], dtype=torch.long)

    text_list = [item["text_ids"] for item in batch]
    max_len = max(t.shape[0] for t in text_list)
    padded_texts = torch.zeros(len(text_list), max_len, dtype=torch.long)
    for i, t in enumerate(text_list):
        padded_texts[i, :t.shape[0]] = t

    return {
        "graph": packed_protein,
        "starts": starts,
        "ends": ends,
        "text_ids": padded_texts,
        "function_text_ids": ft_ids,
    }


# ============================= Text Encoder ================================

class TextEncoder(nn.Module):
    """
    PubMedBERT text encoder rebuilt from scratch (no download needed).
    Structure: BertModel -> mean pool -> text_mlp -> [B, output_dim]
    All weights loaded from ProtST checkpoint.
    """

    # PubMedBERT-abs config (inferred from checkpoint)
    BERT_CONFIG = {
        "vocab_size": 30522,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 512,
    }

    # PubMedBERT-abs tokenizer is identical to standard BERT uncased tokenizer
    TOKENIZER_NAME = "bert-base-uncased"

    def __init__(self, output_dim: int = 512, tokenizer_path: str | None = None):
        super().__init__()
        # Build BERT model from config (random weights, will be loaded later)
        bert_config = BertConfig(**self.BERT_CONFIG)
        self.bert = BertModel(bert_config)

        # Tokenizer: load from local path (no internet needed)
        default_tokenizer_path = os.path.join(
            os.path.dirname(__file__), "..", "scratch", "bert-base-uncased-tokenizer"
        )
        tokenizer_path = tokenizer_path or default_tokenizer_path
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_path)

        self.pad_idx = self.tokenizer.pad_token_id
        self.cls_idx = self.tokenizer.cls_token_id
        self.sep_idx = self.tokenizer.sep_token_id

        hidden = self.BERT_CONFIG["hidden_size"]
        self.text_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_dim),
        )

    def forward(self, text_ids: torch.Tensor) -> torch.Tensor:
        """
        text_ids: [B, T] tokenized text (without CLS/SEP, 0-padded)
        Returns: text_feature [B, output_dim]
        """
        device = text_ids.device
        B, T = text_ids.shape

        # Replace 0-padding with actual pad_id
        text_ids = text_ids.clone()
        text_ids[text_ids == 0] = self.pad_idx

        # Add [CLS] ... [SEP]
        cls_col = torch.full((B, 1), self.cls_idx, dtype=torch.long, device=device)
        sep_col = torch.full((B, 1), self.sep_idx, dtype=torch.long, device=device)
        input_ids = torch.cat([cls_col, text_ids, sep_col], dim=1)
        attention_mask = (input_ids != self.pad_idx).long()

        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [B, T+2, 768]

        # Mean pool over non-special tokens
        special = (
            (input_ids == self.cls_idx) |
            (input_ids == self.sep_idx) |
            (input_ids == self.pad_idx)
        )
        mask = (~special).float().unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)

        return self.text_mlp(pooled)


# ============================= Full Model ==================================

class RegionAttentionHead(nn.Module):
    """
    Attention pooling over region residues.

    Given residue features of a region [L, D], produce a single vector [D]:
      1. A learnable query vector attends to all residue features (keys/values)
      2. Attention weights = softmax(query @ residues^T / sqrt(d))
      3. Output = weighted sum of residues
      4. -> MLP -> final region feature

    This lets the model learn which amino acids in the region matter most.
    """

    def __init__(self, input_dim: int = 512, num_heads: int = 4, output_dim: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads

        # Learnable query: "what functional information is in this region?"
        self.query = nn.Parameter(torch.randn(1, num_heads, self.head_dim) * 0.02)

        # Project residue features to keys and values
        self.key_proj = nn.Linear(input_dim, input_dim)
        self.value_proj = nn.Linear(input_dim, input_dim)

        self.scale = math.sqrt(self.head_dim)

        # Output MLP: attention output -> final region feature
        self.output_mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, output_dim),
        )

    def forward_single(self, residue_feats: torch.Tensor) -> torch.Tensor:
        """
        Process one region.
        residue_feats: [L, D] features of residues in the region
        Returns: [D] single region feature vector
        """
        L, D = residue_feats.shape

        # Keys, Values: [L, num_heads, head_dim]
        keys = self.key_proj(residue_feats).view(L, self.num_heads, self.head_dim)
        values = self.value_proj(residue_feats).view(L, self.num_heads, self.head_dim)

        # Query: [1, num_heads, head_dim]
        query = self.query

        # Attention: [num_heads, 1, L]
        attn = torch.einsum("nhd,lhd->nhl", query, keys) / self.scale
        attn = attn.softmax(dim=-1)  # [num_heads, 1, L]

        # Weighted sum: [num_heads, 1, head_dim]
        out = torch.einsum("nhl,lhd->nhd", attn, values)
        out = out.squeeze(1)  # [num_heads, head_dim]
        out = out.reshape(D)  # [D]

        return self.output_mlp(out)


class RegionTextContrastModel(nn.Module):
    """
    Protein encoder: ESM-2 -> per-residue features
                     -> select [start:end]
                     -> attention pooling -> region_feature
                     -> MLP -> aligned feature
    Text encoder:    PubMedBERT -> text_feature
    Loss: CLIP-style contrastive with same-function-text masking
    """

    def __init__(self, protein_model, text_encoder: TextEncoder,
                 proj_dim: int = 512, num_attn_heads: int = 4):
        super().__init__()
        self.protein_model = protein_model
        self.text_encoder = text_encoder

        # Attention head: replaces mean pool
        self.region_attn = RegionAttentionHead(
            input_dim=proj_dim,
            num_heads=num_attn_heads,
            output_dim=proj_dim,
        )

        # Learnable temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

    def _extract_regions(self, graph, residue_feature, starts, ends):
        """
        Extract region residue features for each sample in the batch.
        Returns a list of tensors, one per sample: [region_len_i, D]
        """
        device = residue_feature.device
        B = graph.batch_size
        num_residues = graph.num_residues.to(device)
        cum_residues = num_residues.cumsum(0)
        offsets = cum_residues - num_residues

        regions = []
        for i in range(B):
            s = offsets[i] + starts[i].to(device)
            e = offsets[i] + ends[i].to(device)
            e = min(e.item(), cum_residues[i].item())
            s = max(s.item(), offsets[i].item())
            s = min(s, e)
            if s >= e:
                s = max(offsets[i].item(), e - 1)
            region_feat = residue_feature[s:e]  # [region_len, D]
            regions.append(region_feat)
        return regions

    @staticmethod
    def _gather_features(tensor: torch.Tensor) -> torch.Tensor:
        """
        Gather tensors from all GPUs. If not in distributed mode, return as is.
        Uses all_gather with backprop support so gradients flow across GPUs.
        """
        if not dist.is_initialized():
            return tensor

        world_size = dist.get_world_size()
        if world_size == 1:
            return tensor

        # all_gather with gradient support
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor)
        # Replace own shard with original (to keep gradients)
        rank = dist.get_rank()
        gathered[rank] = tensor
        return torch.cat(gathered, dim=0)

    @staticmethod
    def _gather_ids(tensor: torch.Tensor) -> torch.Tensor:
        """Gather integer ID tensors from all GPUs (no gradient needed)."""
        if not dist.is_initialized():
            return tensor

        world_size = dist.get_world_size()
        if world_size == 1:
            return tensor

        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor)
        return torch.cat(gathered, dim=0)

    def forward(self, graph, starts, ends, text_ids, function_text_ids):
        # --- Protein: full sequence -> per-residue -> attention pool over region ---
        prot_output = self.protein_model(graph, graph.residue_feature.float())
        residue_feature = prot_output["residue_feature"]   # [total_residues, 512]

        regions = self._extract_regions(graph, residue_feature, starts, ends)
        region_feature = torch.stack(
            [self.region_attn.forward_single(r) for r in regions], dim=0
        )  # [B_local, 512]

        # --- Text: function_text -> text_feature ---
        text_feature = self.text_encoder(text_ids)  # [B_local, 512]

        # --- L2 normalize ---
        region_feature = F.normalize(region_feature, dim=-1)
        text_feature = F.normalize(text_feature, dim=-1)

        # --- Multi-GPU: gather features and ft_ids from all GPUs ---
        B_local = region_feature.shape[0]
        all_region = self._gather_features(region_feature)   # [B_global, 512]
        all_text = self._gather_features(text_feature)       # [B_global, 512]
        all_ft_ids = self._gather_ids(function_text_ids.to(region_feature.device))  # [B_global]

        # --- Contrastive loss ---
        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        logits = logit_scale * all_region @ all_text.t()  # [B_global, B_global]

        B = logits.shape[0]
        device = logits.device

        # Mask false negatives (same function_text, different sample)
        same_text = all_ft_ids.unsqueeze(0) == all_ft_ids.unsqueeze(1)
        diag = torch.eye(B, dtype=torch.bool, device=device)
        false_neg_mask = same_text & ~diag

        NEG_INF = -1e9
        logits_r2t = logits.masked_fill(false_neg_mask, NEG_INF)
        logits_t2r = logits.t().masked_fill(false_neg_mask, NEG_INF)

        targets = torch.arange(B, device=device)
        loss_r2t = F.cross_entropy(logits_r2t, targets)
        loss_t2r = F.cross_entropy(logits_t2r, targets)
        loss = (loss_r2t + loss_t2r) / 2.0

        with torch.no_grad():
            acc_r2t = (logits_r2t.argmax(dim=-1) == targets).float().mean()
            acc_t2r = (logits_t2r.argmax(dim=-1) == targets).float().mean()

        metrics = {
            "loss": loss.item(),
            "acc_r2t": acc_r2t.item(),
            "acc_t2r": acc_t2r.item(),
            "logit_scale": logit_scale.item(),
            "batch_global": B,
        }
        return loss, metrics


# ============================= Build & Load ================================

def load_protst_checkpoint(model: RegionTextContrastModel, ckpt_path: str):
    """
    Load weights from protst_esm2.pth into our model.

    Mapping:
      checkpoint                          -> our model
      protein_model.*                     -> protein_model.*
      text_model.model.bert.*             -> text_encoder.bert.*
      text_model.text_mlp.layers.0.*      -> text_encoder.text_mlp.0.* (Linear)
      text_model.text_mlp.layers.1.*      -> text_encoder.text_mlp.2.* (Linear, skip ReLU at index 1)
      logit_scale                         -> logit_scale
    """
    state = torch.load(ckpt_path, map_location="cpu")["model"]
    model_dict = model.state_dict()
    load_dict = {}

    for ckpt_key, ckpt_val in state.items():
        new_key = None

        if ckpt_key == "logit_scale":
            new_key = "logit_scale"

        elif ckpt_key.startswith("protein_model."):
            new_key = ckpt_key  # same name

        elif ckpt_key.startswith("text_model.model.bert."):
            new_key = ckpt_key.replace("text_model.model.bert.", "text_encoder.bert.", 1)

        elif ckpt_key.startswith("text_model.text_mlp.layers."):
            # torchdrug MLP: layers.0.linear.weight -> nn.Sequential: 0.weight (first Linear)
            #                layers.1.linear.weight -> 2.weight (second Linear, index 2 because ReLU is at 1)
            rest = ckpt_key.replace("text_model.text_mlp.layers.", "")
            parts = rest.split(".")
            layer_idx = int(parts[0])
            param_name = parts[-1]  # weight or bias
            # In our Sequential: [Linear(0), ReLU(1), Linear(2)]
            seq_idx = layer_idx * 2  # 0->0, 1->2
            new_key = f"text_encoder.text_mlp.{seq_idx}.{param_name}"

        if new_key is not None and new_key in model_dict:
            if model_dict[new_key].shape == ckpt_val.shape:
                load_dict[new_key] = ckpt_val

    missing, unexpected = model.load_state_dict(load_dict, strict=False)
    logger.info("Loaded %d/%d keys from ProtST checkpoint", len(load_dict), len(model_dict))
    logger.info("Missing: %d, Unexpected: %d", len(missing), len(unexpected))
    if missing:
        logger.info("Missing keys (first 10): %s", missing[:10])


def build_model(cfg, device):
    # Protein encoder (via torchdrug registry)
    protein_model = core.Configurable.load_config_dict(cfg.protein_model)

    # Text encoder (built from scratch, no download)
    text_encoder = TextEncoder(
        output_dim=cfg.get("proj_dim", 512),
        tokenizer_path=cfg.get("tokenizer_path"),
    )

    model = RegionTextContrastModel(
        protein_model, text_encoder,
        proj_dim=cfg.get("proj_dim", 512),
        num_attn_heads=cfg.get("num_attn_heads", 4),
    )

    # Load ProtST checkpoint (default: ProtST-aligned weights for both encoders + MLPs)
    if cfg.get("protst_checkpoint"):
        load_protst_checkpoint(model, os.path.expanduser(cfg.protst_checkpoint))

    # Raw baseline mode: load raw PubMedBERT weights into text_encoder.bert.
    # In this mode, do NOT set protst_checkpoint in the yaml -- this gives:
    #   - protein_model: raw ESM-2 (from torchdrug PretrainESM.path)
    #   - residue_mlp:   random init
    #   - text_encoder.bert: raw PubMedBERT (loaded here)
    #   - text_mlp:      random init
    #   - region_attn:   random init
    #   - logit_scale:   default log(1/0.07)
    if cfg.get("raw_text_model_path"):
        from safetensors.torch import load_file as _load_sft
        sft_path = os.path.join(os.path.expanduser(cfg.raw_text_model_path),
                                "model.safetensors")
        state = _load_sft(sft_path)
        # HF BertModel saves keys without the "bert." prefix, matching our text_encoder.bert
        # Drop the "pooler.*" keys (text_encoder.bert was built with default BertModel which has pooler).
        missing, unexpected = model.text_encoder.bert.load_state_dict(state, strict=False)
        logger.info("Loaded raw PubMedBERT from %s: missing=%d unexpected=%d",
                    sft_path, len(missing), len(unexpected))
        if missing:
            logger.info("  Missing (first 5): %s", missing[:5])
        if unexpected:
            logger.info("  Unexpected (first 5): %s", unexpected[:5])

    # Freeze encoders if requested
    if cfg.get("freeze_protein_encoder", False):
        for name, p in model.protein_model.named_parameters():
            # Freeze everything except residue_mlp (the projection head after ESM-2)
            if "residue_mlp" not in name:
                p.requires_grad = False
        logger.info("Frozen protein encoder (ESM-2 backbone), residue_mlp stays trainable")

    if cfg.get("freeze_text_encoder", False):
        for name, p in model.text_encoder.bert.named_parameters():
            p.requires_grad = False
        logger.info("Frozen text encoder (PubMedBERT backbone), text_mlp stays trainable")

    # Log trainable vs frozen
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("Trainable: %.2fM / %.2fM (%.1f%%)", trainable/1e6, total/1e6, 100*trainable/total)

    return model.to(device)


# ============================= Training ====================================

def build_optimizer(model, cfg):
    lr = float(cfg.optimizer.lr)
    weight_decay = float(cfg.optimizer.get("weight_decay", 0.01))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logger.info("Optimizer: %d trainable param tensors, lr=%.1e", len(trainable_params), lr)

    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def train_one_epoch(model, raw_model, loader, optimizer, epoch, cfg, device,
                    output_dir, save_every_steps, sw_eval_fn=None,
                    start_step=0):
    """
    Train one epoch with periodic checkpoint saving and optional sliding window eval.

    Args:
        save_every_steps: save checkpoint every N steps within the epoch (0=disabled)
        sw_eval_fn: callable(ckpt_name) to run sliding window eval after saving
        start_step: skip batches before this step (for resuming mid-epoch)
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    global_step_base = (epoch - 1) * len(loader)

    from tqdm import tqdm
    pbar = tqdm(loader, desc=f"Epoch {epoch} train", ncols=120)

    for step, batch in enumerate(pbar):
        if step < start_step:
            continue
        optimizer.zero_grad()

        graph = batch["graph"].to(device)
        loss, metrics = model(
            graph=graph,
            starts=batch["starts"].to(device),
            ends=batch["ends"].to(device),
            text_ids=batch["text_ids"].to(device),
            function_text_ids=batch["function_text_ids"].to(device),
        )

        loss.backward()
        if cfg.get("max_grad_norm", 0) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        optimizer.step()

        bs = graph.batch_size
        total_loss += loss.item() * bs
        total_samples += bs

        pbar.set_postfix(
            loss=f"{metrics['loss']:.4f}",
            r2t=f"{metrics['acc_r2t']:.3f}",
            t2r=f"{metrics['acc_t2r']:.3f}",
            scale=f"{metrics['logit_scale']:.1f}",
        )

        # Mid-epoch save
        if save_every_steps > 0 and (step + 1) % save_every_steps == 0 and is_main_process():
            ckpt_name = f"ckpt_ep{epoch}_step{step+1}"
            ckpt_path = output_dir / f"{ckpt_name}.pth"
            torch.save({"epoch": epoch, "step": step + 1,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict()}, ckpt_path)
            logger.info("Saved %s (loss=%.4f)", ckpt_name, metrics["loss"])

            if sw_eval_fn is not None:
                model.eval()
                sw_eval_fn(str(ckpt_path), ckpt_name)
                model.train()

    pbar.close()
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_r2t = 0.0
    total_t2r = 0.0
    total_n = 0

    from tqdm import tqdm
    pbar = tqdm(loader, desc="Validating", ncols=120)

    for batch in pbar:
        graph = batch["graph"].to(device)
        loss, m = model(
            graph=graph,
            starts=batch["starts"].to(device),
            ends=batch["ends"].to(device),
            text_ids=batch["text_ids"].to(device),
            function_text_ids=batch["function_text_ids"].to(device),
        )
        bs = graph.batch_size
        total_loss += loss.item() * bs
        total_r2t += m["acc_r2t"] * bs
        total_t2r += m["acc_t2r"] * bs
        total_n += bs

    n = max(total_n, 1)
    return {"val_loss": total_loss/n, "val_r2t": total_r2t/n, "val_t2r": total_t2r/n}


# ============================= Main ========================================

def setup_distributed():
    """Initialize DDP if launched with torchrun. Returns (rank, world_size, is_distributed)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        return local_rank, rank, world_size, True
    else:
        return 0, 0, 1, False


def is_main_process():
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def main():
    args = parse_args()
    cfg = load_config(args.config)

    local_rank, rank, world_size, distributed = setup_distributed()
    set_seed(args.seed + rank)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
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
        # Only wrap trainable params in DDP (frozen params don't need sync)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        raw_model = model.module  # for saving state_dict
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
        if is_main_process():
            logger.info("Train: ALL %d samples/epoch, %d batches, %d GPUs (effective batch=%d)",
                        len(train_ds), len(train_loader), world_size,
                        cfg.data.batch_size * world_size)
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
            logger.info("Train: %d texts × %d samples/text = ~%d samples/epoch, %d batches",
                        train_ds.num_function_texts, samples_per_text,
                        len(train_sampler_custom) * cfg.data.batch_size, len(train_sampler_custom))

    val_loader = None
    if val_ds:
        val_loader = DataLoader(
            val_ds, batch_size=cfg.data.get("val_batch_size", cfg.data.batch_size),
            shuffle=False, num_workers=cfg.data.get("num_workers", 4),
            collate_fn=collate_region_batch, drop_last=False, pin_memory=True,
        )

    # --- Optimizer ---
    optimizer = build_optimizer(raw_model, cfg)

    # --- Resume from checkpoint ---
    resume_epoch = 0
    resume_step = 0
    if args.resume:
        ckpt_path, resume_epoch, resume_step = find_resume_checkpoint(output_dir)
        if ckpt_path is not None:
            ckpt_data = torch.load(ckpt_path, map_location=device)
            raw_model.load_state_dict(ckpt_data["model"])
            if "optimizer" in ckpt_data:
                optimizer.load_state_dict(ckpt_data["optimizer"])
                logger.info("Resume: restored optimizer state")
            else:
                logger.info("Resume: no optimizer state in checkpoint, using fresh optimizer")
            logger.info("Resume: loaded %s (epoch=%d, step=%d)", ckpt_path.name, resume_epoch, resume_step)
            del ckpt_data
        else:
            logger.info("Resume: no validated checkpoint found, training from scratch")

    # --- Sliding window eval setup ---
    sw_cfg = cfg.get("sliding_window_eval", {})
    sw_enabled = sw_cfg.get("enabled", False)
    sw_max_samples = sw_cfg.get("max_samples", 500)
    sw_stride = sw_cfg.get("stride", 0)
    sw_stride_ratio = sw_cfg.get("stride_ratio", 0.2)
    sw_topk = sw_cfg.get("topk", 10)
    sw_step_size = sw_cfg.get("window_step", 30)  # 30, 60, 90, ...
    sw_max_window = sw_cfg.get("max_window", 400)  # from valid data max patch len
    sw_window_sizes = list(range(sw_step_size, sw_max_window + 1, sw_step_size))

    sw_valid_records = None
    sw_eval_dir = output_dir / "eval_results"
    if sw_enabled and is_main_process():
        sw_eval_dir.mkdir(parents=True, exist_ok=True)
        from script.eval_sliding_window import (
            load_valid_data, evaluate_sample, aggregate_metrics
        )
        valid_file = cfg.data.get("valid_file")
        if valid_file:
            sw_valid_records = load_valid_data(
                valid_file, max_seq_len=cfg.data.get("max_seq_len", 1024),
                max_samples=sw_max_samples,
            )
            logger.info("SW eval: %d samples, windows=%s, stride=%d, topk=%d",
                        len(sw_valid_records), sw_window_sizes, sw_stride, sw_topk)

    def run_sw_eval(ckpt_path: str, ckpt_name: str):
        """Run sliding window eval on current model weights."""
        if sw_valid_records is None:
            return
        from script.eval_sliding_window import evaluate_sample, aggregate_metrics
        results = []
        for rec in sw_valid_records:
            r = evaluate_sample(raw_model, rec, device, sw_window_sizes, sw_stride, sw_topk,
                                stride_ratio=sw_stride_ratio)
            if r is not None:
                results.append(r)
        if not results:
            return
        metrics = aggregate_metrics(results, sw_topk)
        logger.info("  SW eval %s: top1_iou=%.4f  best_iou_top%d=%.4f  hit@%d=%.4f",
                    ckpt_name, metrics["top1_iou_mean"],
                    sw_topk, metrics[f"best_iou_in_top{sw_topk}_mean"],
                    sw_topk, metrics[f"hit_at_{sw_topk}"])
        # Save: metrics + per-sample details including top-K predictions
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
                "topk": r["topk_details"],  # top-K with start,end,similarity,iou,recall,precision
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
    best_val_loss = float("inf")
    save_every_steps = cfg.train.get("save_every_steps", 0)
    start_epoch = resume_epoch if resume_epoch > 0 else 1

    for epoch in range(start_epoch, cfg.train.num_epoch + 1):
        if train_sampler_dist is not None:
            train_sampler_dist.set_epoch(epoch)

        # For the resume epoch, skip to resume_step; subsequent epochs start from 0
        epoch_start_step = resume_step if epoch == resume_epoch else 0

        t0 = time.time()
        train_loss = train_one_epoch(
            model, raw_model, train_loader, optimizer, epoch, cfg, device,
            output_dir, save_every_steps,
            sw_eval_fn=run_sw_eval if (sw_enabled and is_main_process()) else None,
            start_step=epoch_start_step,
        )
        if is_main_process():
            logger.info("Epoch %d  train_loss=%.4f  %.1fs", epoch, train_loss, time.time() - t0)

        # End-of-epoch save
        if is_main_process():
            ckpt_name = f"ckpt_epoch_{epoch}"
            torch.save({"epoch": epoch, "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict()},
                       output_dir / f"{ckpt_name}.pth")

            # Sliding window eval at end of epoch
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
