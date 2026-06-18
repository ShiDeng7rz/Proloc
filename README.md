# ProLoc source snapshot

This source snapshot contains the code, configurations and evaluation scripts
used for the ProLoc experiments.

Important entry points:

- `script-AF/run_residue_classify_attn_af.py`: ProLoc model and training entry.
- `script-AF/anchor_free_components.py`: anchor-free span proposal utilities.
- `script-AF/evaluate_unified.py`: unified evaluator for the final tables.
- `residue_classify_esm2_protst_attn_af/test_full_af.py`: full-test inference.
- `paper_eval/wrong_query_control/`: matched wrong-query control scripts.
- `paper_eval/homology_transfer/`: MMseqs2-based homology-transfer reference.

Large checkpoints, cached features, intermediate MMseqs2 databases and raw
per-sample outputs are intentionally excluded. Processed benchmark splits are
archived separately in the Zenodo benchmark artifact.
