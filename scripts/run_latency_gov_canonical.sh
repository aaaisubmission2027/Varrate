#!/bin/bash
#SBATCH --job-name=latency_gov_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# The gov_report half of tab:latency. Job 20478076 ran both tasks under a 1h interactive wall and
# TIMED OUT in gov_report repeat 2, banking passage complete (rep0/1/2) and gov_report at rep0/1.
#
# WHY IT DID NOT FIT, measured: the two tasks differ by ~150x in decode, not ~1x.
#   passage_retrieval_en  gen ~= 3 tok      -> ~1.3 s/example
#   gov_report            gen ~= 442-457 tok -> ~17 s/example
# So gov_report alone is ~61 min (n=18 x 4 configs x 3 repeats), which cannot fit a 60 min cap even
# as its own slice. Hence the normal partition at 1:30 (needs ~65 min with load; ~25 min margin).
#
# --exclusive is scientifically required here and is NOT dropped to schedule faster: wall-clock is
# the measurand, so a co-tenant contending for memory bandwidth/PCIe is a confound.
#
# SLICING BY TASK IS SAFE BY CONSTRUCTION: latency_bench.py:127 has `for task in TASKS` as the OUTER
# loop with the alternating config order (rep % 2 -> forward/reversed) nested INSIDE it, so each task
# already runs the full config list in both orders independently. Splitting by CONFIG would destroy
# that design; splitting by task does not touch it.
#
# AND IT IS CHECKABLE, not just argued. The timed-out job produced gov_report rep0/rep1 with a WARM
# allocator (they ran after passage); this job produces them COLD. If the cold rep0/rep1 reproduce the
# warm ones, the per-task warm-up state provably does not matter -- which is the one residual doubt
# about task-slicing a wall-clock benchmark. Compare before merging:
#   /path/to/team_workdir/kvpress_results/latency_canonical/latency.json      (warm, rep0/rep1)
#   /path/to/team_workdir/kvpress_results/latency_canonical_gov/latency.json  (cold, rep0/rep1/rep2)
#
# The passage smoke is skipped: its bookkeeping asserts passed today in job 20478076, and the same
# assert (acc["n"] == n*NLAYERS) runs inside the main loop anyway, so nothing goes unchecked.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
LB="latency_bench_${SLURM_JOB_ID:-$$}.py"                    # unique per-job runner copy
cp "$REPO/src/latency_bench.py" "$EVAL/$LB"
trap 'rm -f "$EVAL/$LB"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/latency_canonical_gov     # own dir: never clobber the banked passage half

date "+GOV_START %H:%M:%S"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv 2>/dev/null | head -2   # record the timing instrument

echo "=== gov_report ONLY: full/snapkv/varrate/kivi @KR20, n=18, 3 alternating repeats ==="
RUN_TASKS="gov_report" RUN_CONFIGS="full,snapkv:0.20,varrate:0.20,kivi:2:2" \
  RUN_N=22 RUN_WARMUP=4 RUN_REPEATS=3 python "$LB" "$OUT"
date "+GOV_END %H:%M:%S"
echo "LATENCY_GOV_CANONICAL_DONE"
