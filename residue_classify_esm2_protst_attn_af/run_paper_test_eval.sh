#!/usr/bin/env bash
# Serial test eval pipeline for TexPat-AF paper main table.
# Runs test eval on A/B/C/E variants' best ckpts, then evaluate_unified.py
# for each, then aggregate.
#
# Usage (single 4-GPU machine):
#   bash residue_classify_esm2_protst_attn_af/run_paper_test_eval.sh
#   GPUS=4,5,6,7 bash residue_classify_esm2_protst_attn_af/run_paper_test_eval.sh
#
# Outputs:
#   paper_eval/<method>.json       ← per-method metric JSON
#   paper_eval/comparison.csv       ← single-GT comparison table
#   paper_eval/comparison.multi_gt.csv  ← multi-GT (AF 卖点) table
#
# ETA on 4× 3090 24G: ~2.5h (4 variants × ~35min test eval + ~10min eval_unified)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ============================================================================
# Config
# ============================================================================

GPUS="${GPUS:-0,1,2,3}"
PY="/home/nfs05/anaconda3/envs/lps-protst/bin/python"

RAW_TEST="/home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit_raw/test.jsonl.gz"
PAPER_DIR="paper_eval"
mkdir -p "$PAPER_DIR"

# Variant table: name | config_path | ckpt_path | output_dir | test_script | has_af
declare -a VARIANTS=(
    "A|residue_classify_esm2_raw_attn/config_raw.yaml|residue_classify_esm2_raw_attn/output_raw/ckpt_epoch_8.pth|residue_classify_esm2_raw_attn/output_raw/test_full_results|residue_classify_esm2_raw_attn/test_full.sh|0"
    "B|residue_classify_esm2_protst_attn_af/config_live_stage1_rawattn_adaln_pre_raw.yaml|residue_classify_esm2_protst_attn_af_output_live_stage1_rawattn_adaln_pre_raw/ckpt_epoch_5.pth|residue_classify_esm2_protst_attn_af_output_live_stage1_rawattn_adaln_pre_raw/test_results|residue_classify_esm2_protst_attn_af/test_full_af.sh|0"
    "C|residue_classify_esm2_protst_attn_af/config_ablation_C_film_adalnpost_af_raw.yaml|residue_classify_esm2_protst_attn_af_output_ablation_C_film_adalnpost_af_raw/ckpt_epoch_5.pth|residue_classify_esm2_protst_attn_af_output_ablation_C_film_adalnpost_af_raw/test_results|residue_classify_esm2_protst_attn_af/test_full_af.sh|1"
    "E|residue_classify_esm2_protst_attn_af/config_ablation_E_film_af_raw.yaml|residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/ckpt_epoch_5.pth|residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/test_results|residue_classify_esm2_protst_attn_af/test_full_af.sh|1"
)

# Master port — shifted per variant
declare -A MASTER_PORTS=(
    ["A"]=29640
    ["B"]=29641
    ["C"]=29642
    ["E"]=29643
)

# ============================================================================
# Pre-flight checks
# ============================================================================

echo "================================================================"
echo " TexPat-AF paper test eval pipeline (serial)"
echo "   GPUS         = $GPUS"
echo "   RAW_TEST     = $RAW_TEST"
echo "   PAPER_DIR    = $PAPER_DIR"
echo "================================================================"

echo "[preflight] Verifying ckpts exist..."
for variant_line in "${VARIANTS[@]}"; do
    IFS='|' read -r name config ckpt outdir script has_af <<< "$variant_line"
    if [ ! -f "$ckpt" ]; then
        echo "ERROR: ckpt not found for $name: $ckpt"
        exit 1
    fi
    if [ ! -f "$config" ]; then
        echo "ERROR: config not found for $name: $config"
        exit 1
    fi
    if [ ! -f "$script" ]; then
        echo "ERROR: test script not found for $name: $script"
        exit 1
    fi
    echo "  [$name] ckpt=$ckpt ✓"
done

if [ ! -f "$RAW_TEST" ]; then
    echo "ERROR: raw test file not found: $RAW_TEST"
    exit 1
fi
echo "  raw test file ✓"

# Check no rival GPU jobs running on this machine (best effort)
if pgrep -f "run_residue_classify" > /dev/null; then
    echo "WARN: Existing run_residue_classify processes detected. They will share GPUs with this script."
    echo "      ps -ef | grep -E 'run_residue_classify' | grep -v grep"
fi

echo ""

# ============================================================================
# Phase 1: Run test eval for each variant (serial)
# ============================================================================

for variant_line in "${VARIANTS[@]}"; do
    IFS='|' read -r name config ckpt outdir script has_af <<< "$variant_line"
    port="${MASTER_PORTS[$name]}"

    echo "================================================================"
    echo " [Phase 1] Variant $name — test eval"
    echo "   config = $config"
    echo "   ckpt   = $ckpt"
    echo "   outdir = $outdir"
    echo "   port   = $port"
    echo "================================================================"

    mkdir -p "$outdir"

    # Check if test eval already done
    ckpt_name=$(basename "$ckpt" .pth)
    expected_output="$outdir/${ckpt_name}.json"
    if [ -f "$expected_output" ]; then
        # Check if per_sample exists (file has per_sample field)
        if $PY -c "import json; d=json.load(open('$expected_output')); exit(0 if 'per_sample' in d else 1)" 2>/dev/null; then
            echo "  [skip] $expected_output already has per_sample, skipping test eval"
            continue
        fi
    fi

    t0=$(date +%s)
    CONFIG="$config" \
    CKPT="$ckpt" \
    TEST_FILE="$RAW_TEST" \
    RESULTS_DIR="$outdir" \
    SAVE_PER_SAMPLE=1 \
    GPUS="$GPUS" \
    MASTER_PORT="$port" \
    bash "$script"
    t1=$(date +%s)

    echo ""
    echo "  → $name test eval finished in $((t1-t0))s"
    echo ""
done

# ============================================================================
# Phase 2: Run evaluate_unified.py for each method
# ============================================================================

EVAL_UNIFIED="$PY script-AF/evaluate_unified.py"

run_eval() {
    local method_name="$1"
    local per_sample="$2"
    local method_type="$3"
    local out="$PAPER_DIR/${method_name}.json"

    echo "  [eval] $method_name (type=$method_type) → $out"
    $EVAL_UNIFIED eval \
        --raw-benchmark "$RAW_TEST" \
        --per-sample "$per_sample" \
        --method-type "$method_type" \
        --method-name "$method_name" \
        --output "$out"
    echo ""
}

echo "================================================================"
echo " [Phase 2] Run evaluate_unified.py per method"
echo "================================================================"

# A — direct only
run_eval "Ours-A-Direct" \
    "residue_classify_esm2_raw_attn/output_raw/test_full_results/ckpt_epoch_8.json" \
    "ours-path1"

# B — direct only (no AF)
run_eval "Ours-B-Direct" \
    "residue_classify_esm2_protst_attn_af_output_live_stage1_rawattn_adaln_pre_raw/test_results/ckpt_epoch_5.json" \
    "ours-path1"

# C — direct + AF (two evals on same per_sample)
run_eval "Ours-C-Direct" \
    "residue_classify_esm2_protst_attn_af_output_ablation_C_film_adalnpost_af_raw/test_results/ckpt_epoch_5.json" \
    "ours-path1"
run_eval "Ours-C-AF" \
    "residue_classify_esm2_protst_attn_af_output_ablation_C_film_adalnpost_af_raw/test_results/ckpt_epoch_5.json" \
    "ours-af"

# E — direct + AF
run_eval "Ours-E-Direct" \
    "residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/test_results/ckpt_epoch_5.json" \
    "ours-path1"
run_eval "Ours-E-AF" \
    "residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/test_results/ckpt_epoch_5.json" \
    "ours-af"

# ============================================================================
# Phase 3: Aggregate into comparison CSV
# ============================================================================

echo "================================================================"
echo " [Phase 3] Aggregate comparison CSV"
echo "================================================================"

$EVAL_UNIFIED aggregate \
    --inputs \
        "$PAPER_DIR/Ours-A-Direct.json" \
        "$PAPER_DIR/Ours-B-Direct.json" \
        "$PAPER_DIR/Ours-C-Direct.json" \
        "$PAPER_DIR/Ours-C-AF.json" \
        "$PAPER_DIR/Ours-E-Direct.json" \
        "$PAPER_DIR/Ours-E-AF.json" \
    --output "$PAPER_DIR/comparison.csv"

echo ""
echo "================================================================"
echo " ✓ All done. Outputs:"
echo "   $PAPER_DIR/comparison.csv          ← single-GT 主表"
echo "   $PAPER_DIR/comparison.multi_gt.csv ← multi-GT (AF 卖点)"
echo "   $PAPER_DIR/Ours-*.json             ← per-method metric JSONs"
echo "================================================================"

# Print a compact summary
echo ""
echo "[summary] Single-GT patch_iou (overall):"
for method in "Ours-A-Direct" "Ours-B-Direct" "Ours-C-Direct" "Ours-C-AF" "Ours-E-Direct" "Ours-E-AF"; do
    if [ -f "$PAPER_DIR/${method}.json" ]; then
        val=$($PY -c "import json; d=json.load(open('$PAPER_DIR/${method}.json')); print(f\"{d['metrics']['overall'].get('iou@1', 0):.4f}\")")
        printf "  %-20s  iou@1 = %s\n" "$method" "$val"
    fi
done

echo ""
echo "[summary] Multi-GT recall@10 (iou≥0.5) on visible_multi_site:"
for method in "Ours-A-Direct" "Ours-B-Direct" "Ours-C-Direct" "Ours-C-AF" "Ours-E-Direct" "Ours-E-AF"; do
    if [ -f "$PAPER_DIR/${method}.json" ]; then
        val=$($PY -c "import json; d=json.load(open('$PAPER_DIR/${method}.json')); m=d.get('multi_gt_metrics', {}).get('visible_multi_site', {}); print(f\"{m.get('multi_site_recall@10_iou50', 0):.4f}\")")
        printf "  %-20s  multi_recall@10_iou50 = %s\n" "$method" "$val"
    fi
done
