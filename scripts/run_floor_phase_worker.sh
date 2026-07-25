#!/bin/bash
#SBATCH --job-name=floor_phase
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# F5 worker: ONE aggressive budget per job (launch all five with submit_floor_phase.sh), tracing
# rank allocation so scripts/../src/analyze_floor_phase.py can test the closed-form floor-binding
# threshold. Short and shared, so the five slices backfill.
#   FLOOR_KR   the budget for this slice (e.g. 0.07)
#   FLOOR_SUB  output subdir under kvpress_results/floor_phase (e.g. kr7)
#
# Runs BOTH arms (default r_min=16 and r_min=0). At the budgets where the floor is slack they are
# identical by construction; if the floor really starts binding, removing it must change the
# allocation -- so their divergence is an independent confirmation of the transition, not just a
# parity check.
#
# RUN_FRACTION=0.1 (~20 examples/task): floor occupancy is a property of the ALLOCATION, measured per
# forward pass, and converges in a handful of passes -- at 32 layers x 20 examples x 3 tasks that is
# already ~2k traces and millions of coded tokens. the ablation branch's version runs the full 200 examples
# x 3 tasks x 2 arms x 5 budgets (~6k generations, ~14GB of traces) to answer the same question, and
# at KR<=9% the accuracy numbers it also produces are not usable anyway.
#
# Uses the canonical trace press via RUN_LOG_RANKS (router_run_pex.py -> VarRateTracePress). His
# script drives router_run.py with RUN_LOG_RANKS=1, which passes log_ranks= to the sha-pinned
# VarRatePress and raises TypeError on canonical -- the same blocker as F3-1.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis"; exit 1; }
KR="${FLOOR_KR:?set FLOOR_KR, e.g. 0.07}"
SUB="${FLOOR_SUB:?set FLOOR_SUB, e.g. kr7}"

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cp "$REPO/src/varrate_trace_press.py" "$EVAL/varrate_trace_press.py"    # identical bytes across jobs
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/floor_phase/$SUB

echo "=== SMOKE (2%) KR=$KR: trace path + tag before the slice ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:${KR}" \
  RUN_FRACTION=0.02 RUN_LOG_RANKS=1 python "$PEX" "${OUT}_smoke" || { echo "SMOKE_FAILED at KR=$KR"; exit 1; }
rm -rf "${OUT}_smoke"

echo "=== SLICE KR=$KR: rmin={16 default, 0}, 3 tasks, 10% fraction, rank tracing ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en gov_report musique" \
  RUN_CONFIGS="varrate:${KR},varrate:${KR}:mass:waterfill:rmin0" \
  RUN_FRACTION=0.1 RUN_DUMP_PEX=1 RUN_LOG_RANKS=1 python "$PEX" "$OUT"
echo "FLOOR_PHASE_${SUB}_DONE"
