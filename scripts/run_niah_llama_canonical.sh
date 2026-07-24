#!/bin/bash
#SBATCH --job-name=niah_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL NIAH worker (fig:niah / tab:niah) -- PARAMETRIC: one config-slice per job, so the sweep runs
# as parallel 2-GPU jobs instead of one 36h monolith. Launch all slices with submit_niah_parallel.sh.
# The needle set is pinned by seed and the haystack by revision, so slices build bit-identical inputs
# and their per-tag results merge exactly. Each slice writes its OWN dir (audit S1: no shared-dir races).
#   NIAH_PHASE_CONFIGS  (default full,snapkv:0.20,kivi:2,varrate:0.20)  -- the config slice
#   NIAH_PHASE_OUT      (default main)                                  -- subdir under niah_canonical/
#   NIAH_PHASE_SEED     (default 1234 = the controlled protocol)
#   NIAH_PHASE_LENS     (default "16384 32768 65536 131072")
#   NIAH_PHASE_NVAR     (default 15 -> n=75/cell)
# Fix set vs the bfxa runs: R1 pinned offline haystack loaded before the model, no fallback; R2/R3 STRICT
# OOM; R4/R6 self-describing results.json; R5 digit-run metric; R7 dumps on; S3 smoke gate + basis guard;
# S4 canonical env; S7 KIVI re-included as a slice; C2 seed2 slice quantifies needle-set variability.
#
# ***ACID TEST*** (basis-independent slices must reproduce that controlled log exactly):
#     full slice:   16K/32K/64K/128K = 98.7 / 100.0 / 98.7 / 98.7
#     snapkv slice: 16K/32K/64K/128K = 100.0 / 66.7 / 48.0 / 100.0
# VarRate (that basis: 100/100/92.0/100) is informative -- the canonical basis may shift the 64K cell.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt        # canonical basis (runner asserts it exists)
export NIAH_MAXMEM="10,10"                                  # ONE 2-way shard for ALL lengths (128K needs it;
                                                            # that shard-check proved sharding is accuracy-neutral)
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

CFG="${NIAH_PHASE_CONFIGS:-full,snapkv:0.20,kivi:2,varrate:0.20}"
SUB="${NIAH_PHASE_OUT:-main}"
SEED="${NIAH_PHASE_SEED:-1234}"
LENS="${NIAH_PHASE_LENS:-16384 32768 65536 131072}"
NVAR="${NIAH_PHASE_NVAR:-15}"
SMOKECFG="${CFG%%,*}"                                        # smoke this slice's FIRST config at 128K

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
NR="niah_run_${SLURM_JOB_ID:-$$}.py"                         # unique per-job runner copy (concurrency-safe)
cp "$REPO/src/niah_run.py" "$EVAL/$NR"
trap 'rm -f "$EVAL/$NR"' EXIT                                # always clean up the per-job runner copy
cd "$EVAL"
OUT="/path/to/team_workdir/kvpress_results/niah_canonical/${SUB}"

echo "=== SMOKE (STRICT): one 128K prefill for '$SMOKECFG' on the 2-GPU shard -- OOM crashes HERE ==="
NIAH_LENS="131072" NIAH_DEPTHS="50" NIAH_VARIANTS=1 RUN_CONFIGS="$SMOKECFG" NIAH_SEED="$SEED" \
  python "$NR" "${OUT}_smoke" || { echo "SMOKE_FAILED (shard does not fit 128K for $SMOKECFG)"; exit 1; }
rm -rf "${OUT}_smoke"                                        # discard the smoke output

echo "=== SLICE '$SUB': configs=$CFG lens=$LENS seed=$SEED nvar=$NVAR (n=$((NVAR*5))/cell) ==="
NIAH_SEED="$SEED" NIAH_LENS="$LENS" NIAH_DEPTHS="10 30 50 70 90" NIAH_VARIANTS="$NVAR" \
  RUN_CONFIGS="$CFG" python "$NR" "$OUT"
echo "NIAH_SLICE_${SUB}_DONE"
