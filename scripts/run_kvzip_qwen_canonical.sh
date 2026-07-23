#!/bin/bash
#SBATCH --job-name=kvzip_qw_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL KVzip re-gate (Qwen) -- fixes issues #1-#5 vs the original bfxa run.
#   #1 snapshot: HF_HOME = canonical /path/to/team_workdir/hf_cache; router_run_pex.py pins LongBench rev 2e9ade51.
#   #2 basis:    canonical /path/to/team_workdir/pca_bases_qwen.pt  --  NOT pca_bases_qwen_pex.pt, and NO recalibrate step
#                (the original Qwen run silently recalibrated a *_pex basis; that is exactly what we are removing).
#   #3 checkout: canonical kvpress /path/to/team_workdir/baselines/kvpress + conda pytorch_fresh.
#   #5 pin:      kvzippin measured in the AGNOSTIC regime too (fair-pin robustness line).
#
# ***ACID TEST*** (SETUP_CANONICAL.md): in the AGNOSTIC block, the printed
#     [kvzip_kr20] qasper = ??    MUST be 44.11 (n=200)
# 44.11 -> environment reproduced, all numbers now match Table 1/2. Still 45.89 -> the kvpress
# version differs; match commit d689d7f and re-run before trusting anything.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt           # canonical basis (issue #2) -- NOT *_pex
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5   # canonical snapshot (issue #1)
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation           # canonical kvpress (issue #3)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"                 # unique per-job copy (note #3: concurrency-safe)
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"              # the pinned/fixed runner
trap 'rm -f "$EVAL/$PEX"' EXIT                             # always clean up the per-job copy
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/kvzip_pex_qwen

echo "=== SMOKE (2%): dataset/basis/runner sanity ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.20,kvzip:0.20" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke"                                       # note #2: discard the 2% smoke output

echo "=== AGNOSTIC (decisive; ACID TEST -> [kvzip_kr20] qasper must be 44.11; +kvzippin = check #5) ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en musique qasper" \
  RUN_CONFIGS="pca:0.20,snapkv:0.20,adakv:0.20,varrate:0.20,kvzip:0.20,kvzippin:0.20" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/agnostic"

echo "=== AWARE (KVzip gets SnapKV's 64-token pin) ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en musique qasper" \
  RUN_CONFIGS="snapkv:0.20,varrate:0.20,kvzippin:0.20" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/aware"
echo "KVZIP_QW_CANONICAL_DONE"
