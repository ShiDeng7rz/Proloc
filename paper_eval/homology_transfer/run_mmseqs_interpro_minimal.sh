#!/usr/bin/env bash
set -euo pipefail

cd /home/zfs01/liups/ProtST-main

OUT_DIR=${OUT_DIR:-paper_eval/homology_transfer/mmseqs_interpro_minimal}
THREADS=${THREADS:-32}
MAX_SEQS=${MAX_SEQS:-100}
TOP_K=${TOP_K:-10}
MIN_PROJ_COV=${MIN_PROJ_COV:-0.0}
MMSEQS_BIN=${MMSEQS_BIN:-mmseqs}

SCRIPT=paper_eval/homology_transfer/homology_transfer_baseline.py
TRAIN_JSONL=/home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit_raw/train.jsonl.gz
TEST_JSONL=/home/zfs01/fanjx/data/clean_domin_site/data/benchmark_build/v1/final_explicit_raw/test.jsonl.gz

mkdir -p "${OUT_DIR}"

python3 "${SCRIPT}" prepare \
  --train-jsonl "${TRAIN_JSONL}" \
  --test-jsonl "${TEST_JSONL}" \
  --out-dir "${OUT_DIR}"

if ! command -v "${MMSEQS_BIN}" >/dev/null 2>&1; then
  echo "ERROR: MMseqs2 binary not found: ${MMSEQS_BIN}" >&2
  echo "Install/load MMseqs2, or set MMSEQS_BIN=/path/to/mmseqs and rerun." >&2
  exit 127
fi

"${MMSEQS_BIN}" easy-search \
  "${OUT_DIR}/test_proteins.fasta" \
  "${OUT_DIR}/train_proteins.fasta" \
  "${OUT_DIR}/mmseqs_hits.tsv" \
  "${OUT_DIR}/tmp_mmseqs" \
  --threads "${THREADS}" \
  -s 7.5 \
  --max-seqs "${MAX_SEQS}" \
  --format-output query,target,pident,alnlen,qstart,qend,tstart,tend,evalue,bits,qseq,tseq

python3 "${SCRIPT}" project \
  --train-annotations "${OUT_DIR}/train_annotations.jsonl" \
  --test-annotations "${OUT_DIR}/test_annotations.jsonl" \
  --mmseqs-hits "${OUT_DIR}/mmseqs_hits.tsv" \
  --output "${OUT_DIR}/homology_transfer_predictions.jsonl" \
  --top-k "${TOP_K}" \
  --max-hits-per-query "${MAX_SEQS}" \
  --min-projection-coverage "${MIN_PROJ_COV}"

python3 "${SCRIPT}" evaluate \
  --predictions "${OUT_DIR}/homology_transfer_predictions.jsonl" \
  --method-name "MMseqs2 homology transfer" \
  --top-k "${TOP_K}" \
  --output "${OUT_DIR}/homology_transfer_metrics.json"

echo "Done. Outputs:"
echo "  ${OUT_DIR}/prepare_summary.json"
echo "  ${OUT_DIR}/mmseqs_hits.tsv"
echo "  ${OUT_DIR}/homology_transfer_predictions.jsonl"
echo "  ${OUT_DIR}/homology_transfer_predictions.summary.json"
echo "  ${OUT_DIR}/homology_transfer_metrics.json"
echo "  ${OUT_DIR}/homology_transfer_metrics.tsv"
