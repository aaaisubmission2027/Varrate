#!/bin/bash
#SBATCH --job-name=ruler_local_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# Review follow-up F4, step 2/2: evaluate full/SnapKV/VarRate @KR20 on the locally generated RULER
# data at 32K/65K/128K -- a second, harder task family (multi-needle discrimination + real-text QA)
# at the same lengths as the NIAH sweep. Run scripts/setup_ruler_local_canonical.sh FIRST.
#
# Fixes vs the ablation branch's run_ruler_32k_128k_local.sh:
#   F4-1: it did `cp $REPO/src/{pca_press,varrate_press}.py $EVAL/` -- overwriting the SHARED eval-dir
#         presses (measured: that src/varrate_press.py differs from the deployed one by 85 lines),
#         which would silently change what VarRate means for every concurrently running job. This
#         copies ONLY its own runner, under a per-job name, and never touches the presses.
#   F4-2: it ran --gpus=1 with no sharding, so full@128K OOMs and was skipped via
#         RUN_SKIP_FULL_AT=131072 -- leaving the most important length with NO uncompressed ceiling to
#         interpret the compressed cells against. This uses the same 2-GPU shard as the NIAH sweep
#         (NIAH_MAXMEM=10,10), so full runs at every length and nothing is skipped.
#   F4-8: RUN_N is now PER TASK, so the 4-task mix stays balanced instead of a pooled random draw.
#   F4-9: canonical env + pinned snapshot; 6h wall (generation is separate and takes minutes).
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
[ -d "$RULER_DATA_DIR/32768" ] || { echo "No data at $RULER_DATA_DIR/32768 -- run setup_ruler_local_canonical.sh first"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
LC="router_run_longctx_local_${SLURM_JOB_ID:-$$}.py"          # per-job copy; presses are NOT touched
cp "$REPO/src/router_run_longctx_local.py" "$EVAL/$LC"
trap 'rm -f "$EVAL/$LC"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/ruler_local_canonical

echo "=== SMOKE (n=1/task, 32K): loader + answer_prefix + metrics before the full sweep ==="
RUN_CTXLENS="32768" RUN_CONFIGS="full,varrate:0.20" RUN_N=1 \
  python "$LC" "${OUT}_smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}_smoke"

echo "=== FULL: full/snapkv/varrate @KR20, ctx 32K/65K/128K, n=10 per task (4 tasks -> 40/length) ==="
RUN_CTXLENS="32768,65536,131072" RUN_CONFIGS="full,snapkv:0.20,varrate:0.20" RUN_N=10 \
  python "$LC" "$OUT"
echo "RULER_LOCAL_CANONICAL_DONE"
