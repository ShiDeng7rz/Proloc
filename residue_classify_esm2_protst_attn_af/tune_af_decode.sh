#!/usr/bin/env bash
# AF decode hyperparameter tuning on valid_5k for Variant E
# (FiLM + xattn + conv + AF, no AdaLN-post; flagship "Ours" in paper).
#
# Iterates AF decode parameters (threshold, method, NMS, min_span_length)
# on valid_5k_raw without retraining. Each config:
#   1. Generate temp YAML with AF decode params overridden
#   2. Run test_full_af.sh on valid_5k (5k samples, ~3-5 min on 4 GPUs)
#   3. Run evaluate_unified.py --method-type ours-af → metrics JSON
#
# Skip logic:
#   - Skip whole config if eval_${tag}.json AND per_sample exist (full done)
#   - If per_sample exists but eval missing → skip inference, only run unified eval
#   - If neither → run both
#
# Usage:
#   bash residue_classify_esm2_protst_attn_af/tune_af_decode.sh
#   GPUS=4,5,6,7 bash residue_classify_esm2_protst_attn_af/tune_af_decode.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

GPUS="${GPUS:-0,1,2,3}"
PY="/home/nfs05/anaconda3/envs/lps-protst/bin/python"

E_CKPT="residue_classify_esm2_protst_attn_af_output_ablation_E_film_af_raw/ckpt_epoch_5.pth"
E_BASE_CONFIG="residue_classify_esm2_protst_attn_af/config_ablation_E_film_af_raw.yaml"
VALID_FILE="/home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit_raw/valid_5k.jsonl.gz"

TUNE_DIR="paper_eval/af_tune"
mkdir -p "$TUNE_DIR"

# ============================================================================
# Configurations to try
# Format: tag | start_threshold | decode_method | nms_iou | min_span_length(opt)
# Default min_span = 2 (current setting).
#
# Hypotheses tested:
#   - Lower threshold (0.1/0.2): capture short raw sites with weak start/end signal
#   - Higher threshold (0.5): filter out noise, sharpen top-1
#   - Single decode method (length vs end_pair): isolate which scoring is better
#   - Higher NMS (0.5/0.7): aggressive merging → cleaner top-10
#   - min_span variations: raw site is 4-30 aa, current min=2
# ============================================================================

declare -a CONFIGS=(
    "baseline|0.3|both|0.3|2"
    "thresh01|0.1|both|0.3|2"
    "thresh02|0.2|both|0.3|2"
    "thresh05|0.5|both|0.3|2"
    "length_only|0.3|length|0.3|2"
    "end_pair_only|0.3|end_pair|0.3|2"
    "nms05|0.3|both|0.5|2"
    "nms07|0.3|both|0.7|2"
    "min_span1|0.3|both|0.3|1"
    "min_span3|0.3|both|0.3|3"
    "combo_low|0.2|both|0.7|1"
    "combo_strict|0.5|length|0.5|3"
)

echo "================================================================"
echo " AF decode tuning on valid_5k (E ckpt_5)"
echo "   GPUS=$GPUS  Configs=${#CONFIGS[@]}  ETA ~${#CONFIGS[@]}×4min"
echo "================================================================"

# ============================================================================
# Phase 1: per-config inference + unified eval
# ============================================================================

ckpt_name=$(basename "$E_CKPT" .pth)   # ckpt_epoch_5

for cfg in "${CONFIGS[@]}"; do
    IFS='|' read -r tag thresh method nms min_span <<< "$cfg"
    echo ""
    echo "================================================================"
    echo " [tune] $tag  thresh=$thresh  method=$method  nms=$nms  min_span=$min_span"
    echo "================================================================"

    out_dir="$TUNE_DIR/run_${tag}"
    mkdir -p "$out_dir"
    per_sample_path="$out_dir/${ckpt_name}.json"
    eval_path="$TUNE_DIR/eval_${tag}.json"
    tmp_config="$TUNE_DIR/cfg_${tag}.yaml"

    # ---- Decide what to run based on existing artifacts ----
    if [ -f "$eval_path" ] && [ -f "$per_sample_path" ]; then
        echo "  [skip] both per_sample and eval exist"
        continue
    fi

    if [ ! -f "$per_sample_path" ]; then
        # Generate temp config: copy base + override AF decode params
        $PY <<EOF
import yaml
with open("$E_BASE_CONFIG") as f: c = yaml.safe_load(f)
c["head"]["af_start_threshold"] = float($thresh)
c["head"]["af_end_threshold"] = float($thresh)
c["head"]["af_decode_method"] = "$method"
c["head"]["af_nms_iou"] = float($nms)
c["head"]["af_min_span_length"] = int($min_span)
c["output_dir"] = "$out_dir"
with open("$tmp_config", "w") as f: yaml.dump(c, f)
EOF

        # Run test_full_af on valid_5k
        CONFIG="$tmp_config" \
        CKPT="$E_CKPT" \
        TEST_FILE="$VALID_FILE" \
        RESULTS_DIR="$out_dir" \
        SAVE_PER_SAMPLE=1 \
        GPUS="$GPUS" \
        MASTER_PORT=29650 \
        bash residue_classify_esm2_protst_attn_af/test_full_af.sh 2>&1 | tail -3
    else
        echo "  [reuse] per_sample exists, only re-running unified eval"
    fi

    # ---- Run evaluate_unified (ours-af) ----
    if [ ! -f "$eval_path" ]; then
        $PY script-AF/evaluate_unified.py eval \
            --raw-benchmark "$VALID_FILE" \
            --per-sample "$per_sample_path" \
            --method-type ours-af \
            --method-name "E-AF-${tag}" \
            --output "$eval_path" 2>&1 | tail -3
    fi

    echo "  → done $tag"
done

# ============================================================================
# Phase 2: comparison summary
# ============================================================================

echo ""
echo "================================================================"
echo " AF decode tuning summary (valid_5k, E ckpt_5, ours-af)"
echo "================================================================"
echo ""

$PY <<'PYEOF'
import json, os, glob

ROOT = "/home/zfs01/liups/ProtST-main/paper_eval/af_tune"
files = sorted(glob.glob(f"{ROOT}/eval_*.json"))
if not files:
    print("No eval JSONs found.")
    raise SystemExit

# WARNING: multi-GT metrics on valid_5k_raw are based on only 4 visible_multi_site
# groups → noise-dominated (each group contributes 25% to mean, so any config
# can shift these by ±0.25 just from sample boundary). Use top-1/site/domain
# for winner selection; multi-GT here is sanity-check only.
N_VALID_MULTI_GROUPS = 4

print(f"{'tag':<16} "
      f"{'top1_iou*':<10} "
      f"{'site@1*':<9} "
      f"{'domain@1*':<10} "
      f"{'best@10*':<10} "
      f"{'bnd_mae*':<10} "
      f"{'rec@10_50†':<11} "
      f"{'all_hit50†':<11} "
      f"{'mean_iou†':<10}")
print("-" * 110)
print("(*) reliable on valid (5000+ samples). "
      "(†) unreliable: only 4 multi-instance groups in valid, "
      "±0.25 noise. Use for sanity-check only; verify on test.")
print("-" * 110)

rows = []
for path in files:
    tag = os.path.basename(path).replace("eval_", "").replace(".json", "")
    with open(path) as f: d = json.load(f)
    sg_o = d['metrics']['overall']
    sg_s = d['metrics'].get('site', {})
    sg_d = d['metrics'].get('domain', {})
    mg = d['multi_gt_metrics']['visible_multi_site']
    row = {
        'tag': tag,
        'top1': sg_o['iou@1'],
        'site': sg_s.get('iou@1', 0.0),
        'domain': sg_d.get('iou@1', 0.0),
        'best10': sg_o['iou_best@10'],
        'bnd_mae': sg_o['boundary_mae@1'],
        'rec50': mg['multi_site_recall@10_iou50'],
        'all_hit50': mg['multi_site_all_hit@10_iou50'],
        'mean_iou': mg['multi_site_mean_iou@10'],
    }
    rows.append(row)
    print(f"{tag:<16} "
          f"{row['top1']:<10.4f} "
          f"{row['site']:<9.4f} "
          f"{row['domain']:<10.4f} "
          f"{row['best10']:<10.4f} "
          f"{row['bnd_mae']:<10.2f} "
          f"{row['rec50']:<11.4f} "
          f"{row['all_hit50']:<11.4f} "
          f"{row['mean_iou']:<10.4f}")

# Highlight winners — reliable metrics first
print()
print("Best on RELIABLE valid metrics (use these to pick winner):")
for metric_key, label, higher in [
    ('top1', 'top-1 iou@1', True),
    ('site', 'site iou@1', True),
    ('domain', 'domain iou@1', True),
    ('best10', 'iou_best@10', True),
    ('bnd_mae', 'boundary_mae@1', False),
]:
    best = max(rows, key=lambda r: r[metric_key]) if higher else min(rows, key=lambda r: r[metric_key])
    print(f"  {label:<28}: {best['tag']:<16} = {best[metric_key]:.4f}")

print()
print(f"Multi-GT metrics on valid (UNRELIABLE, only N={N_VALID_MULTI_GROUPS} groups; "
      f"verify on test):")
for metric_key, label in [
    ('rec50', 'multi_recall@10_iou50'),
    ('all_hit50', 'multi_all_hit@10_iou50'),
    ('mean_iou', 'multi_mean_iou@10'),
]:
    best = max(rows, key=lambda r: r[metric_key])
    print(f"  {label:<28}: {best['tag']:<16} = {best[metric_key]:.4f}  [noisy]")

# Composite winner: rank by top-1 + site + domain
print()
print("Composite winner (top1 + site + domain averaged rank):")
import statistics
metrics_for_composite = ['top1', 'site', 'domain']
ranks_per_method = {row['tag']: [] for row in rows}
for m in metrics_for_composite:
    sorted_rows = sorted(rows, key=lambda r: -r[m])  # highest first
    for rank, r in enumerate(sorted_rows):
        ranks_per_method[r['tag']].append(rank)
avg_ranks = {tag: statistics.mean(ranks) for tag, ranks in ranks_per_method.items()}
winner = min(avg_ranks.items(), key=lambda x: x[1])
print(f"  → winner = {winner[0]} (avg rank {winner[1]:.2f} across top1/site/domain)")
print(f"  → Use this config for final test eval to lock paper number")
PYEOF

echo ""
echo "→ Pick the best config, then run final test eval to lock-in paper number."
