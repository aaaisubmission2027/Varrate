#!/bin/bash
#SBATCH --job-name=aggsw_qw_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL aggressive-budget sweep (Qwen2.5-7B) -- the model where the sweep's headline lives
# (KR8 collapse-to-flat + "parity returns by KR12"). Fixes vs the bfxa run (aggsweep audit):
#   #3: the ENTIRE Qwen sweep previously existed only on the fresh bfxa basis -- and aggressive budgets
#       are exactly where basis quality binds, so the KR12 parity boundary could move by a KR step.
#       This run puts every cell on the canonical basis for the first time.
#   #4: RUN_DUMP_PEX=1 -> paired stats for the parity-boundary claims (significance_aggsweep_pex.py).
#   #5: canonical env end-to-end.  #6: this script's header and done-marker actually say QWEN.
#   #7: smoke discarded.
# Runner unchanged -- router_run_pex.py already parses every spec here.
#
# ***ACID TEST*** (committed canonical results/kivi, basis-independent arm):
#     [kivi_k2v2] passage/gov/musique = 94.95 / 33.33 / 30.82
# (the branch author's sweep printed 94.42/33.16/30.51 -- if THOSE appear, the env is that, not canonical.)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt            # canonical basis -- NO in-job calibration
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5   # canonical snapshot (pinned in runner)
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"                  # unique per-job runner copy (concurrency-safe)
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT                               # always clean up the per-job runner copy
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/aggsweep_pex_qwen
CFG="snapkv:0.08,varrate:0.08,pca:0.08,snapkv:0.10,varrate:0.10,pca:0.10,snapkv:0.12,varrate:0.12,pca:0.12,kivi:2"

echo "=== SMOKE (2%): KR8 tags + kivi branch on Qwen before the full run ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.08,snapkv:0.08,kivi:2" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke"                                        # discard the 2% smoke output

echo "=== AWARE sweep KR8/10/12 + KIVI-2 (ACID -> kivi 94.95/33.33/30.82) ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/aware"
echo "AGGSW_QW_CANONICAL_DONE"
