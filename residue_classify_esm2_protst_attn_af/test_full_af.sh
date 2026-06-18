#!/usr/bin/env bash
# Run full distributed test of one TexPat-AF checkpoint on test.jsonl.gz.
#
# Usage (with default ckpt = live Stage 1 best, epoch 6):
#   bash residue_classify_esm2_protst_attn_af/test_full_af.sh
#
# Or override:
#   CKPT=residue_classify_esm2_protst_attn_af_output_live_stage1_rawattn/ckpt_epoch_4.pth \
#   CONFIG=residue_classify_esm2_protst_attn_af/config_live_stage1_rawattn.yaml \
#     bash residue_classify_esm2_protst_attn_af/test_full_af.sh
#
# Notes:
#   * Always pair CKPT with the CONFIG used to TRAIN it. The config determines
#     the model architecture (use_adaln_zero / use_anchor_free) and whether
#     ProtST overlay vs raw-attn-style text-only overlay is used. The script
#     forces ``protst_checkpoint=null`` + ``raw_text_model_path=null`` at
#     test time so only the ckpt provides the weights.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

ENV_NAME="${ENV_NAME:-lps-protst}"
CONFIG="${CONFIG:-residue_classify_esm2_protst_attn_af/config_live_stage1.yaml}"
CKPT="${CKPT:-residue_classify_esm2_protst_attn_af_output_live_stage1/ckpt_epoch_6.pth}"
TEST_FILE="${TEST_FILE:-/home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit/test.jsonl.gz}"
RESULTS_DIR="${RESULTS_DIR:-residue_classify_esm2_protst_attn_af_output_live_stage1/test_full_results}"
GPUS="${GPUS:-0,1,2,3}"
MASTER_PORT="${MASTER_PORT:-29636}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-2}"
TOP_K="${TOP_K:-10}"
THRESHOLD="${THRESHOLD:-0.5}"
SMOOTHING="${SMOOTHING:-9}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
SAVE_PER_SAMPLE="${SAVE_PER_SAMPLE:-0}"

NPROC="$(awk -F',' '{print NF}' <<<"$GPUS")"
mkdir -p "$RESULTS_DIR"

ckpt_name=$(basename "$CKPT" .pth)
OUTPUT="$RESULTS_DIR/${ckpt_name}.json"
LOG="$RESULTS_DIR/${ckpt_name}.log"

EXTRA_ARGS=()
if [ "$SAVE_PER_SAMPLE" = "1" ]; then
    EXTRA_ARGS+=("--save_per_sample")
fi

echo "========================================================"
echo " TexPat-AF full test (DDP, single ckpt)"
echo "   CONFIG      = $CONFIG"
echo "   CKPT        = $CKPT"
echo "   TEST_FILE   = $TEST_FILE"
echo "   OUTPUT      = $OUTPUT"
echo "   GPUS        = $GPUS  (nproc=$NPROC, port=$MASTER_PORT)"
echo "   BATCH_SIZE  = $BATCH_SIZE"
echo "   MAX_SAMPLES = $MAX_SAMPLES   (0 = all)"
echo "   TOP_K       = $TOP_K"
echo "   THRESHOLD   = $THRESHOLD"
echo "   SMOOTHING   = $SMOOTHING"
echo "   PER_SAMPLE  = $SAVE_PER_SAMPLE"
echo "   LOG         = $LOG"
echo "========================================================"

export CUDA_VISIBLE_DEVICES="$GPUS"

conda run --no-capture-output -n "$ENV_NAME" \
    torchrun \
        --nproc_per_node="$NPROC" \
        --master_port="$MASTER_PORT" \
        residue_classify_esm2_protst_attn_af/test_full_af.py \
        -c "$CONFIG" \
        --ckpt "$CKPT" \
        --test_file "$TEST_FILE" \
        --output "$OUTPUT" \
        --batch_size "$BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --top_k "$TOP_K" \
        --threshold "$THRESHOLD" \
        --smoothing "$SMOOTHING" \
        --max_samples "$MAX_SAMPLES" \
        "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$LOG"
