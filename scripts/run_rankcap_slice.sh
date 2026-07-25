#!/bin/bash
#SBATCH --job-name=rankcap_slice
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# One slice of the basis-rank-cap ablation (query-AWARE regime, per TechnicalAppendix.tex:1111).
# Identical env to run_rankcap_llama_canonical.sh -- only the task/config selection, the basis and
# the output dir differ.
#
# WHY SLICING BY TASK IS SAFE HERE (read from router_run_pex.py:117-142, not assumed):
#   * each task loads its own parquet fresh and does `df = df0.copy()` per config -- no carried state
#   * `press, tag = make_press(spec)` is REBUILT per (task, config)
#   * RUN_FRACTION=1.0, so the `random_state=42` subsample at line 119 never executes -- zero RNG
#   * every pex dump stores fp = md5(answers), an example-order fingerprint, so a perturbed example
#     set is detectable after the fact rather than silently averaged in
# Each (task, config) cell is therefore a pure function of (task data, press spec).
#
# The basis verification and the 2% smokes are NOT repeated here: they passed in job 20479262 today
# (R2048 basis verified; R1024 passage reproduced the acid value 99.5 exactly). Repeating them would
# cost ~10 min of a 60 min wall for no new information.
#
#   RC_TASKS    space list, e.g. "gov_report"
#   RC_CONFIGS  comma list, e.g. "varrate:0.20:mass:waterfill:R256"
#   RC_BASIS    orig | ext   (ext = the R=2048 extended basis)
#   RC_OUT      subdir name under rankcap_pex_llama_aware/
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
ORIG=/path/to/team_workdir/pca_bases_llama31.pt
EXT=/path/to/team_workdir/pca_bases_llama31_r2048.pt

case "${RC_BASIS:?set RC_BASIS}" in
  orig) export PCA_BASES="$ORIG" ;;
  ext)  export PCA_BASES="$EXT"  ;;
  *) echo "RC_BASIS must be orig|ext, got '${RC_BASIS}'"; exit 1 ;;
esac
[ -f "$PCA_BASES" ] || { echo "MISSING basis $PCA_BASES"; exit 1; }
export QUERY_AWARE=1                                         # the published regime for this ablation
export RUN_FRACTION=1.0 RUN_DUMP_PEX=1

TASKS="${RC_TASKS:?set RC_TASKS}"
CFG="${RC_CONFIGS:?set RC_CONFIGS}"
SUB="${RC_OUT:?set RC_OUT}"

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cp "$REPO/src/varrate_rank_press.py" "$EVAL/varrate_rank_press.py"
cd "$EVAL"
OUT="/path/to/team_workdir/kvpress_results/rankcap_pex_llama_aware/${SUB}"

echo "=== SLICE '$SUB': tasks='$TASKS' configs='$CFG' basis=$RC_BASIS ($PCA_BASES) aware=1 ==="
RUN_TASKS="$TASKS" RUN_CONFIGS="$CFG" python "$PEX" "$OUT"
echo "RANKCAP_SLICE_${SUB}_DONE"
