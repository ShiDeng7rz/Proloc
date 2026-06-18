#!/usr/bin/env python3
"""Stochastic Weight Averaging (SWA) — average multiple checkpoints' weights.

Averages the ``model`` state dict across N input checkpoints and saves the
result to a new .pth file with the same schema as a normal training ckpt
(``{"epoch": ..., "model": ..., "optimizer": ...}``), so downstream
``test_full_af.py`` can load it with no modification.

Usage:
    python script-AF/swa_ckpt.py \\
        --inputs ckpt_epoch_6.pth ckpt_epoch_7.pth ckpt_epoch_8.pth \\
                 ckpt_epoch_9.pth ckpt_epoch_10.pth \\
        --output ckpt_swa_ep6_ep10.pth

The averaged ckpt typically reduces single-ckpt valid-overfit noise and
improves out-of-distribution test performance.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs", nargs="+", required=True,
        help="Paths to ckpts to average (≥2).",
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to write the averaged ckpt.",
    )
    parser.add_argument(
        "--weights", nargs="+", type=float, default=None,
        help="Optional per-ckpt weights (default: equal). Must match len(--inputs).",
    )
    return parser.parse_args()


def load_state(path: str) -> dict:
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu", weights_only=False)
    # Training ckpts wrap weights under "model"; bare-state-dict ckpts don't.
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        return state["model"]
    return state


def main() -> None:
    args = parse_args()
    if len(args.inputs) < 2:
        raise ValueError("Need at least 2 inputs to average.")
    if args.weights is not None:
        if len(args.weights) != len(args.inputs):
            raise ValueError(
                f"--weights ({len(args.weights)}) must match --inputs ({len(args.inputs)})"
            )
        weights = [float(w) for w in args.weights]
        weight_sum = sum(weights)
        if weight_sum <= 0:
            raise ValueError("Sum of --weights must be > 0.")
        weights = [w / weight_sum for w in weights]
    else:
        weights = [1.0 / len(args.inputs)] * len(args.inputs)

    print(f"SWA: averaging {len(args.inputs)} ckpts with weights {weights}", flush=True)
    for p, w in zip(args.inputs, weights):
        print(f"  {w:.4f}  {p}", flush=True)

    # Load first ckpt to seed the average.
    first_state = load_state(args.inputs[0])
    keys = set(first_state.keys())
    averaged: dict[str, torch.Tensor] = {}
    skipped: list[str] = []

    for k in first_state.keys():
        v = first_state[k]
        if not torch.is_tensor(v):
            # Non-tensor (e.g. int counters) — keep as-is from first ckpt.
            averaged[k] = v
            skipped.append(k)
            continue
        if not v.is_floating_point():
            # Integer / bool tensors (e.g. buffer indices) — keep first ckpt's.
            averaged[k] = v.clone()
            skipped.append(k)
            continue
        averaged[k] = v.float() * weights[0]

    # Accumulate the rest.
    for ckpt_path, w in zip(args.inputs[1:], weights[1:]):
        state = load_state(ckpt_path)
        ckpt_keys = set(state.keys())
        if ckpt_keys != keys:
            missing = keys - ckpt_keys
            extra = ckpt_keys - keys
            raise RuntimeError(
                f"Ckpt {ckpt_path} state_dict keys mismatch with first ckpt: "
                f"missing={list(missing)[:5]} extra={list(extra)[:5]}"
            )
        for k, v in state.items():
            if k in skipped:
                continue
            averaged[k] = averaged[k] + v.float() * w
        del state

    # Cast averaged tensors back to original dtype of the first ckpt.
    for k in list(averaged.keys()):
        if k in skipped:
            continue
        averaged[k] = averaged[k].to(first_state[k].dtype)

    out_path = Path(os.path.expanduser(args.output))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": -1,  # sentinel for SWA-averaged ckpt
            "model": averaged,
            "swa_inputs": args.inputs,
            "swa_weights": weights,
        },
        out_path,
    )
    print(f"\nSaved SWA ckpt: {out_path}", flush=True)
    print(
        f"  Averaged {len(args.inputs)} ckpts, {len(averaged)} state_dict keys "
        f"({len(skipped)} non-float skipped).",
        flush=True,
    )


if __name__ == "__main__":
    main()
