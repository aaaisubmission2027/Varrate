#!/bin/bash
#SBATCH --job-name=ruler_ll_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL RULER task-diversity cross-check (tab:ruler). Fixes per the RULER audit:
#   RU1: RULER pinned (simonjegou/ruler@24adceac, pre-fetched) + loaded offline from the snapshot
#        parquet, NO network, NO fallback (the datasets hub-name path fails offline even when cached).
#   RU2: RUN_CTXLENS=16384 only -- the mirror hosts ONLY 4096/8192/16384 (verified via list_repo_files);
#        the runner also SKIPS any absent subset instead of crashing (the original listed 32768/65536/
#        131072 and crashed the job on the second length under set -e).
#   RU3: reports micro (original table's number) AND macro (RULER's official per-task metric) + per-task.
#   RU4/RU5: self-describing results.json (rev, seed, per-length task mix, per-task scores).
#   RU6: canonical env/basis; answers coerced defensively.
# Regime: query-aware (matches router_run.py, the paper's regime for this check).
#
# ***SANITY ANCHOR*** (no same-env prior exists for RULER, so this is a plausibility check, not equality):
#   the paper's bfxa run gave micro Full/SnapKV/VarRate = 90.0 / 81.7 / 82.5 at ctx=16K, n=40. The
#   canonical run should land in the same ballpark and the same ORDERING (Full > {VarRate ~ SnapKV},
#   VarRate/SnapKV gap within the huge n=40 CIs, ~+-9-12). Report BOTH micro and macro; do not treat
#   the micro number as an equality acid.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt        # canonical basis (runner asserts it exists)
export RULER_REV=24adceac8a0e6532936e8d721cd9e9084d2e4686
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
LC="router_run_longctx_${SLURM_JOB_ID:-$$}.py"               # unique per-job runner copy
cp "$REPO/src/router_run_longctx.py" "$EVAL/$LC"
trap 'rm -f "$EVAL/$LC"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/ruler_canonical

echo "=== SMOKE (n=4, ctx=16384): offline load + all 3 configs + micro/macro path ==="
RUN_CTXLENS="16384" RUN_CONFIGS="full,varrate:0.20" RUN_N=4 \
  python "$LC" "${OUT}_smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}_smoke"

echo "=== FULL: RULER ctx=16384, full/snapkv/varrate @KR20, n=40 (micro+macro+per-task) ==="
RUN_CTXLENS="16384" RUN_CONFIGS="full,snapkv:0.20,varrate:0.20" RUN_N=40 \
  python "$LC" "$OUT"
echo "RULER_LL_CANONICAL_DONE"
