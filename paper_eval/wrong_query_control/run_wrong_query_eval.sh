#!/usr/bin/env bash
set -euo pipefail

cd /home/zfs01/liups/ProtST-main

: "${GPUS:?Set GPUS, for example GPUS=0 or GPUS=0,1}"
: "${MASTER_PORT:=29947}"

CONFIG="${CONFIG:-residue_classify_esm2_protst_attn_af/config_ablation_E_film_af_raw.yaml}"
CKPT="${CKPT:-residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/ckpt_epoch_5.pth}"
TEST_FILE="${TEST_FILE:-paper_eval/wrong_query_control/wrong_query_k3.jsonl.gz}"
RESULTS_DIR="${RESULTS_DIR:-paper_eval/wrong_query_control/proloc_direct_wrong_k3}"
TRUE_OUTPUT="${TRUE_OUTPUT:-residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/test_results/ckpt_epoch_5.json}"
SUMMARY_JSON="${SUMMARY_JSON:-paper_eval/wrong_query_control/paired_summary_proloc_direct_wrong_k3.json}"

CONFIG="${CONFIG}" \
CKPT="${CKPT}" \
TEST_FILE="${TEST_FILE}" \
RESULTS_DIR="${RESULTS_DIR}" \
GPUS="${GPUS}" \
MASTER_PORT="${MASTER_PORT}" \
BATCH_SIZE="${BATCH_SIZE:-16}" \
NUM_WORKERS="${NUM_WORKERS:-2}" \
TOP_K="${TOP_K:-10}" \
THRESHOLD="${THRESHOLD:-0.5}" \
SMOOTHING="${SMOOTHING:-9}" \
MAX_SAMPLES="${MAX_SAMPLES:-0}" \
SAVE_PER_SAMPLE=1 \
bash residue_classify_esm2_protst_attn_af/test_full_af.sh

python3 script-AF/evaluate_unified.py eval \
  --raw-benchmark /home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit_raw/test.jsonl.gz \
  --per-sample "${RESULTS_DIR}/ckpt_epoch_5.json" \
  --method-type ours-path1 \
  --method-name ProLoc-Direct-wrong-query-k3 \
  --top-k 10 \
  --output paper_eval/wrong_query_control/eval_proloc_direct_wrong_k3.json

python3 paper_eval/wrong_query_control/summarize_wrong_query_control.py \
  --true-output "${TRUE_OUTPUT}" \
  --wrong-output "${RESULTS_DIR}/ckpt_epoch_5.json" \
  --wrong-jsonl-gz paper_eval/wrong_query_control/wrong_query_k3.jsonl.gz \
  --output-json "${SUMMARY_JSON}"
