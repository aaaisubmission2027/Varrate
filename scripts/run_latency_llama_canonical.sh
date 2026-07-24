#!/bin/bash
#SBATCH --job-name=latency_ll_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL wall-clock latency bench (tab:latency). Fixes per the latency audit:
#   L1: code lives on main and the artifact (latency.json + latency_per_example.json) is written to a
#       canonical path -- the original had NO log, NO json and NO code on main; tab:latency's 8 numbers
#       had zero backing artifacts anywhere.
#   L2: empty_cache() removed from the timing loop (it inflated VarRate specifically, via cudaMalloc
#       churn on its large per-layer transients); now once per config before warmup.
#   L3: compress-accumulator off-by-one fixed (was understating the compress fraction by 5.6%).
#   L4: *** --exclusive *** -- this is the ONE job in the project where it is scientifically required:
#       wall-clock is the measurand, so a co-tenant job contending for memory bandwidth/PCIe is a
#       confound. (Every accuracy job deliberately stays non-exclusive.)
#   L5: RUN_REPEATS=2 with alternating config order, so the cold-baseline order effect is measured.
#   L6: paired per-example bootstrap CI on the overhead vs full (same examples through every config).
#   L7: canonical env + pinned LongBench snapshot, no calibrate-if-missing.
#   L8: generation lengths recorded (the real driver of the retrieval-vs-summarization contrast).
#   L9/L10: regime + host + job metadata self-described; smoke output discarded.
#
# ***ACID / CROSS-CHECK*** (not an equality test -- different instrument, different quantity):
#   the canonical accounted instrument (results/efficiency/efficiency_v3_llama.json @ L=16384) gives
#   VarRate prefill +44.0%, SnapKV +2.0%, KIVI-2 +5.8%. This end-to-end bench must land in the same
#   ORDERING (VarRate >> KIVI > SnapKV on the prefill-dominated task) and VarRate's retrieval overhead
#   should now be <= the original's +41.8% once the allocator artifact (L2) is removed.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt        # canonical basis (runner asserts it exists)
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
LB="latency_bench_${SLURM_JOB_ID:-$$}.py"                    # unique per-job runner copy
cp "$REPO/src/latency_bench.py" "$EVAL/$LB"
trap 'rm -f "$EVAL/$LB"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/latency_canonical

nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv 2>/dev/null | head -2   # record the timing instrument

echo "=== SMOKE (n=3, 1 task, 1 repeat): bookkeeping asserts + both code paths ==="
RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="full,varrate:0.20" RUN_N=3 RUN_WARMUP=1 RUN_REPEATS=1 \
  python "$LB" "${OUT}_smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}_smoke"

# WARMUP=4 / REPEATS=3 (not 2/2): the interactive smoke (job 20453498) measured a LARGE order effect
# that WARMUP=2 does not absorb -- VarRate read 2.402s +-0.891 when it ran second (after full) but
# 1.954s +-0.116 when it ran first, a 23% swing with 7.7x the dispersion. VarRate's per-layer
# transients need more allocator warm-up than selection does, so the first measured examples were
# still growing the pool. RUN_N=22 keeps the measured n at 18, matching the published table.
# 3 repeats (forward/reversed/forward) make convergence checkable rather than assumed.
echo "=== FULL BENCH: full/snapkv/varrate/kivi @KR20, prefill-heavy + decode-heavy task, n=18, 3 repeats ==="
RUN_TASKS="passage_retrieval_en gov_report" RUN_CONFIGS="full,snapkv:0.20,varrate:0.20,kivi:2:2" \
  RUN_N=22 RUN_WARMUP=4 RUN_REPEATS=3 python "$LB" "$OUT"
echo "LATENCY_LL_CANONICAL_DONE"
