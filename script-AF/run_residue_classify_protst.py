#!/usr/bin/env python3
"""
Residue-classify training with ProtST-overlaid encoders + distributed metric-based valid eval.

Identical to `run_residue_classify_raw.py` except the encoders are loaded from
the ProtST checkpoint (via the original `run_residue_classify.build_model`):
  - protein: raw ESM-2-650M then OVERLAID with `cfg.protst_checkpoint`
  - text:    raw PubMedBERT skeleton then OVERLAID with the same checkpoint
             (BERT backbone happens to be unchanged from raw, but the
              text_mlp head is ProtST-trained — see METHOD.md)
  - `cfg.raw_text_model_path` is ignored (build_model doesn't use it)

Eval: every checkpoint save fires the same distributed metric eval as the raw
variant (`metric_eval` config block, valid_5k.jsonl.gz by default).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Reuse the entire training/eval pipeline from the raw variant ...
import script.run_residue_classify_raw as _shared  # noqa: E402

# ... and swap the model builder to the ProtST one (which loads protst_esm2.pth).
from script.run_residue_classify import build_model as _build_model_protst  # noqa: E402

# `_shared.main()` looks up `_shared.build_model_raw` at call time, so this
# module-level rebind is enough to redirect to the ProtST builder.
_shared.build_model_raw = _build_model_protst


if __name__ == "__main__":
    _shared.main()
