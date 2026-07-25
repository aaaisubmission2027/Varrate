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
# ***ACID TEST*** (LLAMA slices; basis-independent arms must reproduce the controlled log exactly):
#     full slice:   16K/32K/64K/128K = 98.7 / 100.0 / 98.7 / 98.7
#     snapkv slice: 16K/32K/64K/128K = 100.0 / 66.7 / 48.0 / 100.0
# VarRate (that basis: 100/100/92.0/100) is informative -- the canonical basis may shift the 64K cell.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# NIAH_PHASE_MODEL selects the model + its canonical basis + its output root (default llama, so every
# previously-submitted slice and the existing niah_canonical/ dirs keep working unchanged).
case "${NIAH_PHASE_MODEL:-llama}" in
  llama) export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
         export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
         ROOT=niah_canonical ;;
  qwen)  export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"       # F2: cross-model replication of the 64K dip
         export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt  # canonical -- never recalibrate
         ROOT=niah_canonical_qwen ;;
  *) echo "NIAH_PHASE_MODEL must be llama|qwen, got ${NIAH_PHASE_MODEL}"; exit 1 ;;
esac
export NIAH_MAXMEM="10,10"                                  # ONE 2-way shard for ALL lengths (128K needs it;
                                                            # the shard-check proved sharding is accuracy-neutral).
                                                            # Qwen's full KV @128K is 7.5GB vs Llama's 17.2GB
                                                            # (28 layers x 4 kv-heads vs 32 x 8), so if the shard
                                                            # fits Llama it comfortably fits Qwen.
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

CFG="${NIAH_PHASE_CONFIGS:-full,snapkv:0.20,kivi:2,varrate:0.20}"
SUB="${NIAH_PHASE_OUT:-main}"
SEED="${NIAH_PHASE_SEED:-1234}"
LENS="${NIAH_PHASE_LENS:-16384 32768 65536 131072}"
NVAR="${NIAH_PHASE_NVAR:-15}"
# F3 opt-in: dump VarRate per-token rank/salience traces (routes to the guarded VarRateTracePress).
# Traces are large -- ~1.18MB per (layer,example) at 128K, so 32 layers x 40 examples ~= 1.5GB per
# length. NIAH_PHASE_RANK_STRIDE keeps every k-th layer to cut that proportionally.
if [ "${NIAH_PHASE_LOGRANKS:-0}" = "1" ]; then
  export NIAH_LOG_RANKS=1
  export NIAH_RANK_LAYER_STRIDE="${NIAH_PHASE_RANK_STRIDE:-1}"
  echo "rank tracing ON (layer stride ${NIAH_RANK_LAYER_STRIDE})"
fi
SMOKECFG="${CFG%%,*}"                                        # smoke this slice's FIRST config at 128K

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
NR="niah_run_${SLURM_JOB_ID:-$$}.py"                         # unique per-job runner copy (concurrency-safe)
cp "$REPO/src/niah_run.py" "$EVAL/$NR"
trap 'rm -f "$EVAL/$NR"' EXIT                                # always clean up the per-job runner copy
cd "$EVAL"
OUT="/path/to/team_workdir/kvpress_results/${ROOT}/${SUB}"          # ROOT is per-model (see NIAH_PHASE_MODEL above)

# Smoke at the LARGEST length this slice actually runs (was hardcoded 131072). The smoke's job is
# "does the biggest cell fit in memory before we commit hours to the sweep" -- for a slice that stops
# at 32K (e.g. the Qwen native-range run, since Qwen2.5-7B's context is 32K) a 128K prefill is both
# wasted time and a length the slice never evaluates.
SMOKELEN=$(echo $LENS | tr ' ' '\n' | sort -n | tail -1)
echo "=== SMOKE (STRICT): one ${SMOKELEN}-token prefill for '$SMOKECFG' on the 2-GPU shard -- OOM crashes HERE ==="
# The smoke dir is per-JOB, not per-OUT. Several slices may share one OUT on purpose: splitting a
# slice by length lets each length run as its own sub-1h interactive job while the per-length
# pred_*.json files still land in one dir and merge for free (analyze_niah_scaling.load_dir globs
# pred_*). With a shared "${OUT}_smoke" those concurrent jobs would race -- the first to finish
# `rm -rf`s the dir out from under the others' in-flight smoke write, failing the OOM gate for a
# reason that has nothing to do with memory.
SMOKEDIR="${OUT}_smoke_${SLURM_JOB_ID:-$$}"
NIAH_LENS="$SMOKELEN" NIAH_DEPTHS="50" NIAH_VARIANTS=1 RUN_CONFIGS="$SMOKECFG" NIAH_SEED="$SEED" \
  python "$NR" "$SMOKEDIR" || { echo "SMOKE_FAILED (shard does not fit ${SMOKELEN} for $SMOKECFG)"; exit 1; }
rm -rf "$SMOKEDIR"                                           # discard the smoke output

echo "=== SLICE '$SUB': configs=$CFG lens=$LENS seed=$SEED nvar=$NVAR (n=$((NVAR*5))/cell) ==="
NIAH_SEED="$SEED" NIAH_LENS="$LENS" NIAH_DEPTHS="10 30 50 70 90" NIAH_VARIANTS="$NVAR" \
  RUN_CONFIGS="$CFG" python "$NR" "$OUT"
echo "NIAH_SLICE_${SUB}_DONE"
