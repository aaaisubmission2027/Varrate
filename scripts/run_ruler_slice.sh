#!/bin/bash
#SBATCH --job-name=ruler_slice
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# One slice of the RULER long-context cross-check. Identical env to
# run_ruler_local_canonical.sh -- only the ctxlen/config selection and the output dir differ.
#
# WHY SLICING IS SAFE HERE (checked, not assumed): load_local_ruler() samples with
# `pd.Series(recs).sample(n=n_per_task, random_state=seed)` -- an EXPLICIT per-call seed, not a
# global RNG that advances. A ctxlen's draw therefore cannot depend on what ran before it.
# Verified empirically today: probe job 20483595 ran 32K ALONE and canonical job 20478942 ran 32K as
# the first of three, and the two agree exactly (full 95.0 / snapkv 93.12 / varrate 94.38).
#
# EACH SLICE GETS ITS OWN OUT DIR. results.json is rebuilt from scratch by each process (it holds
# only the cells that process computed), so slices sharing one dir would clobber each other's
# aggregate. pred_*.json are per (config, ctxlen) and never collide, but results.json would --
# hence separate dirs plus scripts/merge_slice_results.py.
#
#   RULER_SLICE_CTXLENS  comma list, e.g. "131072"
#   RULER_SLICE_CONFIGS  comma list, e.g. "full" or "snapkv:0.20,varrate:0.20"
#   RULER_SLICE_OUT      subdir name under ruler_local_canonical/
#   RULER_SLICE_SMOKE    1 = one-example OOM gate at this slice's largest ctxlen (default 1)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
export NIAH_MAXMEM="10,10"                                   # F4-2: shard so full@128K actually runs
export RULER_DATA_DIR="${RULER_DATA_DIR:-/path/to/team_workdir/ruler_local/data}"
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis"; exit 1; }
[ -d "$RULER_DATA_DIR/32768" ] || { echo "No data at $RULER_DATA_DIR/32768"; exit 1; }

CTX="${RULER_SLICE_CTXLENS:?set RULER_SLICE_CTXLENS}"
CFG="${RULER_SLICE_CONFIGS:?set RULER_SLICE_CONFIGS}"
SUB="${RULER_SLICE_OUT:?set RULER_SLICE_OUT}"

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
LC="router_run_longctx_local_${SLURM_JOB_ID:-$$}.py"          # per-job copy; presses are NOT touched
cp "$REPO/src/router_run_longctx_local.py" "$EVAL/$LC"
trap 'rm -f "$EVAL/$LC"' EXIT
cd "$EVAL"
OUT="/path/to/team_workdir/kvpress_results/ruler_local_canonical/${SUB}"

# OOM gate at the LARGEST ctxlen this slice runs -- 128K on the 2-GPU shard is untested for RULER
# (unlike NIAH), and a 1-example probe costs ~2 min against a 25 min/config sweep.
if [ "${RULER_SLICE_SMOKE:-1}" = "1" ]; then
  BIG=$(echo "$CTX" | tr ',' '\n' | sort -n | tail -1)
  echo "=== SMOKE (STRICT): n=1/task at ctx=$BIG for '${CFG%%,*}' -- OOM crashes HERE ==="
  RUN_CTXLENS="$BIG" RUN_CONFIGS="${CFG%%,*}" RUN_N=1 \
    python "$LC" "${OUT}_smoke_${SLURM_JOB_ID:-$$}" || { echo "SMOKE_FAILED (ctx=$BIG does not fit)"; exit 1; }
  rm -rf "${OUT}_smoke_${SLURM_JOB_ID:-$$}"
fi

echo "=== SLICE '$SUB': ctxlens=$CTX configs=$CFG n=10/task ==="
RUN_CTXLENS="$CTX" RUN_CONFIGS="$CFG" RUN_N=10 python "$LC" "$OUT"
echo "RULER_SLICE_${SUB}_DONE"
