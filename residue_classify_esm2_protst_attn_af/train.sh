#!/usr/bin/env bash
# Launch TexPat-AF Stage 1: AdaLN-zero + Anchor-Free aux head on top of the
# ProtST FiLM+Attention baseline. Backbone frozen, warm-started from the
# attention baseline ckpt_epoch_9.pth (valid_patch_iou=0.8208).
#
# Mirrors residue_classify_esm2_protst_attn/train.sh — same DDP setup,
# same conda env, same logging convention.
#
# Usage:
#   bash residue_classify_esm2_protst_attn_af/train.sh
#   bash residue_classify_esm2_protst_attn_af/train.sh --resume
#   GPUS=4,5,6,7 bash residue_classify_esm2_protst_attn_af/train.sh
#   CONFIG=residue_classify_esm2_protst_attn_af/config_stage2.yaml \
#     bash residue_classify_esm2_protst_attn_af/train.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

ENV_NAME="${ENV_NAME:-lps-protst}"
CONFIG="${CONFIG:-residue_classify_esm2_protst_attn_af/config.yaml}"
GPUS="${GPUS:-0,1,2,3}"
NPROC="${NPROC:-$(awk -F',' '{print NF}' <<<"$GPUS")}"
# Different port from attn baseline (29615) to allow simultaneous launches.
MASTER_PORT="${MASTER_PORT:-29625}"
# Match the output_dir field in the config (Stage 1 default).
LOG_DIR="${LOG_DIR:-residue_classify_esm2_protst_attn_af_output_stage1}"

export CUDA_VISIBLE_DEVICES="$GPUS"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"

echo "========================================================"
echo " TexPat-AF training (AdaLN-zero + Anchor-Free aux head)"
echo "   REPO_ROOT   = $REPO_ROOT"
echo "   CONFIG      = $CONFIG"
echo "   GPUS        = $GPUS  (nproc=$NPROC, port=$MASTER_PORT)"
echo "   EXTRA ARGS  = $*"
echo "   LOG_FILE    = $LOG_FILE"
echo "========================================================"

conda run --no-capture-output -n "$ENV_NAME" \
    torchrun \
        --nproc_per_node="$NPROC" \
        --master_port="$MASTER_PORT" \
        script-AF/run_residue_classify_attn_af.py \
        -c "$CONFIG" \
        "$@" \
    2>&1 | tee "$LOG_FILE"
