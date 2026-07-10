#!/bin/bash
# Regenerate the per-model PCA bases used throughout the paper.
#
# The bases (pca_bases_*.pt, >100 MB each) are git-ignored — too large for GitHub — so anyone
# reproducing the results builds them locally with this one command. The recipe (calibration
# tasks + slice) is exactly what the paper used; only the OUTPUT DIRECTORY is machine-specific,
# and it is overridable so you are NOT tied to any one account's paths:
#
#   BASES_DIR=/your/writable/path  bash scripts/calibrate.sh          # llama31 + qwen + mistral
#   BASES_DIR=/your/writable/path  bash scripts/calibrate.sh qwen     # just one model
#   BASES_DIR=/your/writable/path  bash scripts/calibrate.sh v1       # a Sec.6 robustness variant
#
# Then point the runners at the result:  PCA_BASES=$BASES_DIR/pca_bases_qwen.pt ...
#
# Requires: the LongBench dataset (Xnhyacinth/LongBench) cached under $HF_HOME (the calibration
# reads a few fixed contexts from it). Set HF_HOME to your own HF cache.
#
# CAVEAT (honest): a regenerated basis is NOT bit-identical to the paper's — fp16 GPU matmuls and
# the exact HF dataset snapshot differ across machines — so absolute numbers land within the Sec.6
# calibration-robustness band (a <1-pt spread on gov_report/musique, within CIs), not exactly on
# the main tables. Relative and ablation comparisons *within a single basis* are unaffected: build
# one basis and use it consistently for a given experiment.
set -euo pipefail

BASES_DIR="${BASES_DIR:-./bases}"
mkdir -p "$BASES_DIR"
cd "$(dirname "$0")/../src"

STD='narrativeqa gov_report hotpotqa'   # the paper's default calibration set (Sec.6 "v0")

calib () {  # $1=out-name  $2=hf-model  $3=CALIB_TASKS  $4=CALIB_SLICE
  echo ">>> calibrating '$1' from $2  (tasks='$3' slice=$4)"
  MODEL_NAME="$2" CALIB_TASKS="$3" CALIB_SLICE="$4" \
    CALIB_OUT="$BASES_DIR/pca_bases_$1.pt" python calibrate_pca.py
  echo ">>> wrote $BASES_DIR/pca_bases_$1.pt"
}

headline () {
  calib llama31 "meta-llama/Llama-3.1-8B-Instruct"   "$STD" 0
  calib qwen    "Qwen/Qwen2.5-7B-Instruct"           "$STD" 0
  calib mistral "mistralai/Mistral-7B-Instruct-v0.2" "$STD" 0
}

case "${1:-all}" in
  all)     headline ;;
  llama31) calib llama31 "meta-llama/Llama-3.1-8B-Instruct"   "$STD" 0 ;;
  qwen)    calib qwen    "Qwen/Qwen2.5-7B-Instruct"           "$STD" 0 ;;
  mistral) calib mistral "mistralai/Mistral-7B-Instruct-v0.2" "$STD" 0 ;;
  v1)      calib v1 "meta-llama/Llama-3.1-8B-Instruct" "$STD" 4 ;;                       # Sec.6: different examples
  v2)      calib v2 "meta-llama/Llama-3.1-8B-Instruct" "qasper multi_news 2wikimqa" 0 ;; # Sec.6: different tasks
  *) echo "usage: BASES_DIR=<dir> bash scripts/calibrate.sh [all|llama31|qwen|mistral|v1|v2]"; exit 1 ;;
esac

echo "done. bases in $BASES_DIR/ — set PCA_BASES to the file you need."
