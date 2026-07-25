#!/bin/bash
#SBATCH --job-name=aggsw_slice
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# PARAMETRIC KR-slice of the canonical aggressive-budget sweep (tab:aggbudget) -- one KR's configs per
# job so the sweep backfills as short ~4h jobs instead of one 15h monolith. Same canonical env/basis,
# pinned snapshot, per-job runner copy, RUN_DUMP_PEX=1 as the monolith. Each slice writes its pex dumps
# to its OWN subdir aggsweep_pex_<model>/<AGGSW_SUB>; significance_aggsweep_pex.py globs across all
# subdirs, so slices pool exactly (per-(tag,task) pex files never collide across KR).
#   AGGSW_MODEL  llama | qwen   (sets MODEL_NAME + canonical PCA_BASES)
#   AGGSW_CFG    comma list of configs for this slice (e.g. snapkv:0.08,varrate:0.08,pca:0.08,kivi:2)
#   AGGSW_SUB    output subdir name (e.g. kr8) -- keeps concurrent slices from clobbering results.json
#
# ***ACID*** (whichever cells land in this slice; same-env priors that MUST reproduce):
#   kivi  llama 100.0/35.25/30.22   qwen 94.95/33.33/30.82   (committed results/kivi)
#   KR10  llama pca 87.0/25.04/18.76, varrate 99.5/25.52/28.35   (canonical floor job 20441586)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
case "${AGGSW_MODEL:?set AGGSW_MODEL=llama|qwen}" in
  llama) export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"; export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt ;;
  qwen)  export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct";         export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt ;;
  *) echo "AGGSW_MODEL must be llama|qwen, got ${AGGSW_MODEL}"; exit 1 ;;
esac
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }
CFG="${AGGSW_CFG:?set AGGSW_CFG=comma-list}"
SUB="${AGGSW_SUB:?set AGGSW_SUB=subdir}"
SMOKECFG="${CFG%%,*}"                                        # smoke this slice's FIRST config

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"                  # unique per-job runner copy (concurrency-safe)
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/aggsweep_pex_${AGGSW_MODEL}

echo "=== SMOKE (2%): $SMOKECFG ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="$SMOKECFG" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke_${SLURM_JOB_ID:-$$}" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke_${SLURM_JOB_ID:-$$}"

echo "=== SLICE ${AGGSW_MODEL}/${SUB} (aware): $CFG ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/${SUB}"
echo "AGGSW_SLICE_${AGGSW_MODEL}_${SUB}_DONE"
