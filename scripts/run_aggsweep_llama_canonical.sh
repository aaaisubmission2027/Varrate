#!/bin/bash
#SBATCH --job-name=aggsw_ll_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL aggressive-budget sweep (Llama), tab:aggbudget + the app:aggbudget KIVI reference sentence.
# Fixes vs the bfxa run (aggsweep audit): canonical env/basis end-to-end (#5), RUN_DUMP_PEX=1 so the
# parity-boundary claims get paired stats (#4), per-job runner copy + trap, smoke gate + cleanup (#7).
# Regenerating the KIVI cells canonically also dissolves the in-print 28.9-vs-30.2 contradiction (#1):
# one canonical number will exist for each KIVI cell. Regime: AWARE explicit (the table's stated regime).
# Runner is unchanged -- router_run_pex.py already parses every spec here (snapkv/varrate/pca @0.08/0.10/0.12, kivi:2).
#
# ***ACID TEST*** (same-env priors that MUST reproduce exactly):
#   committed canonical results/kivi:            [kivi_k2v2]    passage/gov/musique = 100.0 / 35.25 / 30.22
#   canonical floor job (20441586, same env):    [pca_kr10]     passage/gov/musique = 87.0  / 25.04 / 18.76
#                                                [varrate_kr10] passage/gov/musique = 99.5  / 25.52 / 28.35
# (the branch author's sweep printed 87.0/25.1/18.76 and 99.5/25.45/28.74 for those KR10 cells -- if THOSE appear,
#  the env is that, not canonical.)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt        # canonical basis -- no recalibration, ever
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5   # canonical snapshot (pinned in runner)
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"                  # unique per-job runner copy (concurrency-safe)
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT                               # always clean up the per-job runner copy
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/aggsweep_pex_llama
CFG="snapkv:0.08,varrate:0.08,pca:0.08,snapkv:0.10,varrate:0.10,pca:0.10,snapkv:0.12,varrate:0.12,pca:0.12,kivi:2"

echo "=== SMOKE (2%): KR8 tags + kivi branch before the full run ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.08,snapkv:0.08,kivi:2" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke"                                        # discard the 2% smoke output

echo "=== AWARE sweep KR8/10/12 + KIVI-2 (ACID -> kivi 100.0/35.25/30.22; KR10 pca 87.0/25.04/18.76, varrate 99.5/25.52/28.35) ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/aware"
echo "AGGSW_LL_CANONICAL_DONE"
