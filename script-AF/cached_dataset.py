"""Cached-feature dataset + collator for TexPat-AF training.

Skips the frozen ProtST encoder forward by reading pre-computed residue /
text features from disk. The cache format is exactly the packed ProtST
feature cache produced by ``tex2pat-pylate``'s
``cache_official_protst_features.py`` + ``pack_official_protst_features.py``:
each shard contains flat ``residue_feature_flat`` / ``text_feature`` /
``text_token_feature_flat`` tensors plus per-sample offsets.

The dataset returns per-sample dicts; the collator packs them into batches
matching the contract expected by ``TexPatAFModel.forward_cached``:

  residue_feature   [N_total, D=512]   packed, sample boundaries via num_residues
  text_pooled       [B, D=512]
  text_token_feature[B, T_max, 768]   padded, mask says which positions are real
  text_token_mask   [B, T_max]         bool
  num_residues      [B]                long
  region_mask_flat  [N_total]          binary GT residue label (built from spans)
  metas             list[dict]         per-sample {sample_id, protein_id, ...}
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler


# ============================================================================
# Dataset
# ============================================================================


class PackedCachedDataset(Dataset):
    """Read a packed ProtST feature cache split (lazily, one shard at a time).

    The shard layout is binary-compatible with ``tex2pat-pylate``'s
    ``PackedOfficialProtSTFeatureDataset``; this implementation is a minimal
    self-contained re-port that depends only on standard library + torch (no
    tex2pat-pylate imports) so it can live inside the ProtST-main repo.
    """

    def __init__(
        self,
        cache_dir,
        *,
        split: str | None = None,
        shard_cache_size: int = 2,
    ) -> None:
        root = Path(cache_dir)
        split_dir = root / split if split is not None else root
        if not split_dir.exists():
            raise FileNotFoundError(f"Feature cache split directory not found: {split_dir}")
        metadata_path = split_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Feature cache metadata not found: {metadata_path}")
        self.cache_dir = split_dir
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not bool(self.metadata.get("packed")):
            raise ValueError(
                f"Feature cache at {split_dir} is not packed (format_version<2). "
                f"Re-pack with pack_official_protst_features.py before using."
            )
        if not bool(self.metadata.get("cache_text_token_features")):
            raise ValueError(
                f"Feature cache at {split_dir} was built without "
                f"--cache-text-token-features; rebuild before using TexPat-AF "
                f"(needs text_token_feature_flat for cross-attention)."
            )
        self.shard_cache_size = max(int(shard_cache_size), 1)
        self._shard_cache: OrderedDict[int, dict] = OrderedDict()

        shard_entries = self.metadata.get("shards", [])
        self.shards: list[dict] = []
        running_total = 0
        for index, entry in enumerate(shard_entries):
            count = int(entry["num_records"])
            self.shards.append({
                "index": index,
                "path": self.cache_dir / str(entry["file"]),
                "num_records": count,
                "start": running_total,
                "end": running_total + count,
            })
            running_total += count
        self.num_records = int(self.metadata.get("num_records", running_total))
        if self.num_records != running_total:
            raise ValueError(
                f"Feature cache metadata num_records={self.num_records} != "
                f"shard total={running_total}."
            )

    def __len__(self) -> int:
        return self.num_records

    def _load_shard(self, shard_index: int) -> dict:
        if shard_index in self._shard_cache:
            payload = self._shard_cache.pop(shard_index)
            self._shard_cache[shard_index] = payload
            return payload
        shard = self.shards[shard_index]
        payload = torch.load(shard["path"], map_location="cpu", weights_only=False)
        self._shard_cache[shard_index] = payload
        while len(self._shard_cache) > self.shard_cache_size:
            self._shard_cache.popitem(last=False)
        return payload

    def _locate(self, index: int) -> tuple[int, int]:
        """Binary-search the shard containing ``index``; return (shard_idx, local_idx)."""

        lo, hi = 0, len(self.shards) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            shard = self.shards[mid]
            if index < shard["start"]:
                hi = mid - 1
            elif index >= shard["end"]:
                lo = mid + 1
            else:
                return mid, index - int(shard["start"])
        raise IndexError(index)

    @staticmethod
    def _read_int(payload: dict, field: str, local_index: int, default: int = 0) -> int:
        value = payload.get(field)
        if value is None:
            return default
        if torch.is_tensor(value):
            return int(value[local_index].item())
        return int(value[local_index])

    @staticmethod
    def _read_list_value(payload: dict, field: str, local_index: int, default=None):
        value = payload.get(field)
        if value is None:
            return default
        return value[local_index]

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += self.num_records
        if index < 0 or index >= self.num_records:
            raise IndexError(index)
        shard_index, local_index = self._locate(index)
        payload = self._load_shard(shard_index)

        offsets = payload["residue_offsets"]
        start = int(offsets[local_index].item())
        end = int(offsets[local_index + 1].item())

        text_offsets = payload["text_token_offsets"]
        t_start = int(text_offsets[local_index].item())
        t_end = int(text_offsets[local_index + 1].item())

        return {
            "residue_feature": payload["residue_feature_flat"][start:end],
            "text_feature": payload["text_feature"][local_index],
            "text_token_feature": payload["text_token_feature_flat"][t_start:t_end],
            "num_residues": end - start,
            "span_start0": self._read_int(payload, "span_start0", local_index),
            "span_end0": self._read_int(payload, "span_end0", local_index),
            "sample_id": self._read_list_value(payload, "sample_id", local_index, default=""),
            "protein_id": self._read_list_value(payload, "protein_id", local_index, default=""),
            "interpro_id": self._read_list_value(payload, "interpro_id", local_index, default=""),
            "kind": self._read_list_value(payload, "kind", local_index, default=""),
            "site_type": self._read_list_value(payload, "site_type", local_index, default=""),
        }


# ============================================================================
# Sampler — shard-local sampling so each rank reads contiguous shards
# ============================================================================


class ShardLocalBatchSampler(Sampler[int]):
    """Per-rank sampler that streams whole shards in order, avoiding random IO.

    Each rank receives a contiguous block of shard indices (deterministic given
    the seed + epoch). Within its block the sampler yields *all* sample indices
    from those shards, optionally shuffled across samples *within* a shard
    (preserves shard-local cache hit) but shards themselves are visited in
    block order.
    """

    def __init__(
        self,
        dataset: PackedCachedDataset,
        *,
        rank: int,
        world_size: int,
        shuffle_within_shards: bool = True,
        shuffle_shards: bool = True,
        seed: int = 0,
    ) -> None:
        world_size = max(int(world_size), 1)
        rank = int(rank)
        if rank < 0 or rank >= world_size:
            raise ValueError(f"Invalid rank/world_size: rank={rank}, world_size={world_size}")
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size
        self.shuffle_within_shards = bool(shuffle_within_shards)
        self.shuffle_shards = bool(shuffle_shards)
        self.seed = int(seed)
        self.epoch = 0
        self._sample_count = self._compute_sample_count()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._sample_count = self._compute_sample_count()

    def _shard_permutation(self) -> list[int]:
        """Epoch-consistent shard permutation (same on all ranks)."""

        indices = list(range(len(self.dataset.shards)))
        if self.shuffle_shards and len(indices) > 1:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            permutation = torch.randperm(len(indices), generator=generator).tolist()
            indices = [indices[index] for index in permutation]
        return indices

    def _ranked_shard_indices_for(self, rank: int) -> list[int]:
        """Shard indices assigned to a specific rank under this epoch's permutation."""

        indices = self._shard_permutation()
        shards_per_rank = (len(indices) + self.world_size - 1) // self.world_size
        start = rank * shards_per_rank
        end = min(start + shards_per_rank, len(indices))
        return indices[start:end]

    def _ranked_shard_indices(self) -> list[int]:
        return self._ranked_shard_indices_for(self.rank)

    def _compute_sample_count(self) -> int:
        """Sample count emitted by *each* rank, aligned to the global minimum.

        When ``num_shards % world_size != 0`` the trailing rank receives one
        fewer shard than the rest, which means the trailing rank also has fewer
        samples. DDP requires every rank to run the same number of forward /
        backward steps, so we trim every rank's sample list to the per-rank
        minimum here. The discarded samples (always from the tail of each
        rank's longer-shard list) are re-shuffled into the next epoch via
        ``set_epoch`` because shard permutation depends on epoch.
        """

        per_rank_counts: list[int] = []
        for r in range(self.world_size):
            shard_indices = self._ranked_shard_indices_for(r)
            count = 0
            for shard_index in shard_indices:
                count += int(self.dataset.shards[shard_index]["num_records"])
            per_rank_counts.append(count)
        if not per_rank_counts:
            return 0
        return min(per_rank_counts)

    def __len__(self) -> int:
        return self._sample_count

    def __iter__(self):
        ranked = self._ranked_shard_indices()
        emitted = 0
        limit = self._sample_count
        for shard_index in ranked:
            if emitted >= limit:
                return
            shard = self.dataset.shards[shard_index]
            sample_indices = list(range(int(shard["start"]), int(shard["end"])))
            if self.shuffle_within_shards:
                generator = torch.Generator()
                generator.manual_seed(self.seed + self.epoch + shard_index)
                permutation = torch.randperm(len(sample_indices), generator=generator).tolist()
                sample_indices = [sample_indices[i] for i in permutation]
            for idx in sample_indices:
                if emitted >= limit:
                    return
                yield idx
                emitted += 1


# ============================================================================
# Collators
# ============================================================================


def _build_region_mask_flat(
    span_start0_list: list[int],
    span_end0_list: list[int],
    num_residues: list[int],
) -> torch.Tensor:
    """Construct flat ``[N_total]`` binary GT residue mask from per-sample spans."""

    chunks: list[torch.Tensor] = []
    for start, end, length in zip(span_start0_list, span_end0_list, num_residues):
        mask = torch.zeros(int(length), dtype=torch.float)
        clip_start = max(0, min(int(start), int(length)))
        clip_end = max(clip_start, min(int(end), int(length)))
        mask[clip_start:clip_end] = 1.0
        chunks.append(mask)
    if not chunks:
        return torch.empty(0, dtype=torch.float)
    return torch.cat(chunks, dim=0)


def cached_train_collate(batch: list[dict]) -> dict:
    """Collator for training. Produces packed tensors + region_mask_flat."""

    return _cached_collate(batch, want_metas=False)


def cached_eval_collate(batch: list[dict]) -> dict:
    """Collator for metric eval. Produces packed tensors + per-sample metas."""

    return _cached_collate(batch, want_metas=True)


def _cached_collate(batch: list[dict], *, want_metas: bool) -> dict:
    residue_chunks: list[torch.Tensor] = []
    text_pooled_chunks: list[torch.Tensor] = []
    text_token_chunks: list[torch.Tensor] = []
    text_token_lengths: list[int] = []
    num_residues: list[int] = []
    span_start0: list[int] = []
    span_end0: list[int] = []
    metas: list[dict] = []

    for record in batch:
        residue_chunks.append(record["residue_feature"])
        text_pooled_chunks.append(record["text_feature"])
        token_feature = record["text_token_feature"]
        text_token_chunks.append(token_feature)
        text_token_lengths.append(int(token_feature.shape[0]))
        num_residues.append(int(record["num_residues"]))
        span_start0.append(int(record["span_start0"]))
        span_end0.append(int(record["span_end0"]))
        if want_metas:
            metas.append({
                "sample_id": record.get("sample_id", ""),
                "protein_id": record.get("protein_id", ""),
                "interpro_id": record.get("interpro_id", ""),
                "kind": record.get("kind", ""),
                "site_type": record.get("site_type", ""),
                "start": int(record["span_start0"]),
                "end": int(record["span_end0"]),
            })

    residue_feature = torch.cat(residue_chunks, dim=0)        # [N_total, D]
    text_pooled = torch.stack(text_pooled_chunks, dim=0)      # [B, D]
    num_residues_tensor = torch.tensor(num_residues, dtype=torch.long)

    # Pad text_token_feature to [B, T_max, 768] + build mask
    if text_token_chunks:
        max_tok_len = max(text_token_lengths)
        text_dim = int(text_token_chunks[0].shape[-1])
        batch_size = len(text_token_chunks)
        padded = text_token_chunks[0].new_zeros((batch_size, max_tok_len, text_dim))
        mask = torch.zeros((batch_size, max_tok_len), dtype=torch.bool)
        for i, token_feature in enumerate(text_token_chunks):
            length = int(token_feature.shape[0])
            padded[i, :length] = token_feature
            mask[i, :length] = True
    else:
        padded = torch.zeros(0, 0, 0)
        mask = torch.zeros(0, 0, dtype=torch.bool)

    region_mask_flat = _build_region_mask_flat(span_start0, span_end0, num_residues)

    result = {
        "residue_feature": residue_feature,
        "text_feature": text_pooled,
        "text_token_feature": padded,
        "text_token_mask": mask,
        "num_residues": num_residues_tensor,
        "region_mask_flat": region_mask_flat,
    }
    if want_metas:
        result["metas"] = metas
    return result
