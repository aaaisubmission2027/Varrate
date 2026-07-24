#!/bin/bash
#SBATCH --job-name=floor_ll_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL floor + rmin x stride rerun (Llama) -- merges the branch author's three bfxa jobs (abl_rmin0_bfxa,
# run_agg_kr10_llama, run_agg_kr15_llama) into one canonical job. Fixes per the floor audit:
#   #1: RUN_LOG_RANKS=1 dumps canonical rank traces + scripts/analyze_rank_dist.py regenerates the
#       0.0% / decile / 10-45x evidence that was previously unreproducible from the repo.
#   #2: regenerates tab:rmin's default column canonically (that 30.04/31.76 vs canonical 30.45/31.97).
#   #3: runs through the FIXED runner (strict rmin<N>/s<N> parsing; VarRateTracePress).
#   #4: produces the first canonical rmin0/s64/KR10/KR15 cells (aware regime).
#   #5: canonical env end-to-end (pinned snapshot, canonical basis, no calibrate-if-missing, no .env).
#   #9: smoke discarded; pex dumps for paired parity tests (significance_floor_pex.py).
# Regime: AWARE only, explicit -- every floor claim in the paper (tab:rmin, tab:aggfloor, fig:decile's
# "climb toward the query at the end") is defined in the query-aware regime; the agnostic varrate cells
# are already covered by the ctrl/sigalloc canonical jobs.
#
# ***ACID TEST*** (KR20 block; canonical committed results/llama_main):
#     [varrate_kr20] passage_retrieval_en = 99.5    gov_report = 30.45    musique = 31.97
# (the branch author's rmin0 job printed 30.04/31.76 for the same cells -- if THOSE appear, the env is that, not canonical.)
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
cp "$REPO/src/varrate_trace_press.py" "$EVAL/varrate_trace_press.py"       # fixed import name; identical bytes
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/floor_pex_llama
T="passage_retrieval_en gov_report musique"

echo "=== SMOKE (2%): rmin/stride parsing + trace dump before the full run ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.10,varrate:0.10:mass:waterfill:rmin0:s64" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 RUN_LOG_RANKS=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
ls "${OUT}/smoke/"rank_log_varrate_rmin0_s64_kr10_*.pt >/dev/null || { echo "SMOKE_FAILED: no trace dumped"; exit 1; }
rm -rf "${OUT}/smoke"                                        # discard the 2% smoke output

echo "=== KR20 (tab:rmin; ACID -> varrate 99.5 / 30.45 / 31.97) ==="
QUERY_AWARE=1 RUN_TASKS="$T" RUN_CONFIGS="varrate:0.20,varrate:0.20:mass:waterfill:rmin0" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 RUN_LOG_RANKS=1 python "$PEX" "${OUT}/kr20"

echo "=== KR15 (floor extension) ==="
QUERY_AWARE=1 RUN_TASKS="$T" RUN_CONFIGS="pca:0.15,varrate:0.15,varrate:0.15:mass:waterfill:rmin0" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 RUN_LOG_RANKS=1 python "$PEX" "${OUT}/kr15"

echo "=== KR10 (tab:aggfloor: floor x stride crossed) ==="
QUERY_AWARE=1 RUN_TASKS="$T" \
  RUN_CONFIGS="pca:0.10,varrate:0.10,varrate:0.10:mass:waterfill:rmin0,varrate:0.10:mass:waterfill:s64,varrate:0.10:mass:waterfill:rmin0:s64" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 RUN_LOG_RANKS=1 python "$PEX" "${OUT}/kr10"

echo "=== ANALYZE: regenerate the floor/decile evidence from the canonical traces ==="
python "$REPO/scripts/analyze_rank_dist.py" "${OUT}/kr20"
python "$REPO/scripts/analyze_rank_dist.py" "${OUT}/kr15" --base-tag varrate_kr15 --rmin0-tag varrate_rmin0_kr15 --out "${OUT}/kr15/rank_dist.png"
python "$REPO/scripts/analyze_rank_dist.py" "${OUT}/kr10" --base-tag varrate_kr10 --rmin0-tag varrate_rmin0_kr10 --out "${OUT}/kr10/rank_dist.png"
echo "FLOOR_LL_CANONICAL_DONE"
