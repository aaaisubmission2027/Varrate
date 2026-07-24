#!/bin/bash
#SBATCH --job-name=latency_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION ONLY (interactive, <1h; NOT exclusive -- this validates correctness, not timing).
#   step 0: reproduce the ORIGINAL L3 off-by-one, then prove the new bookkeeping is exact
#   step 1: real run (2 configs x 2 repeats, n=3) -- exercises the in-runner assert
#           acc.n == n*NLAYERS (the L3 fix, enforced at runtime), the alternating config order (L5),
#           the paired bootstrap summary (L6), and the self-describing artifacts (L1/L9)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
LB="latency_bench_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/latency_bench.py" "$EVAL/$LB"
trap 'rm -f "$EVAL/$LB"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/latency_smoke_interactive

echo "=== STEP 0: L3 off-by-one -- old bookkeeping vs new ==="
python - <<'EOF'
N, WARMUP, LAYERS = 20, 2, 32
# ORIGINAL: single loop, accumulator reset at i == WARMUP (AFTER that example already ran)
acc = {"n": 0}; totals = []
for i in range(N):
    acc["n"] += LAYERS
    if i == WARMUP: acc["n"] = 0
    if i >= WARMUP: totals.append(1.0)
old = acc["n"] / len(totals)
# FIXED: separate warmup loop, reset BETWEEN loops
acc2 = {"n": 0}; t2 = []
for i in range(WARMUP): acc2["n"] += LAYERS          # warmup
acc2["n"] = 0                                        # reset between loops
for i in range(WARMUP, N): acc2["n"] += LAYERS; t2.append(1.0)
new = acc2["n"] / len(t2)
print(f"  original calls_per_example = {old:.2f}  (TRUE {LAYERS}) -> compress fraction understated {100*(1-old/LAYERS):.1f}%")
print(f"  fixed    calls_per_example = {new:.2f}  (TRUE {LAYERS}) -> exact")
assert abs(old - LAYERS) > 1 and new == LAYERS, "L3 demonstration failed"
print("  OK L3: bug reproduced on the old logic, exact under the new logic")
EOF

echo "=== STEP 1: real 2-config x 2-repeat run (runtime assert + order alternation + paired summary) ==="
RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="full,varrate:0.20" RUN_N=4 RUN_WARMUP=1 RUN_REPEATS=2 \
  python "$LB" "${OUT}/run" || { echo "SMOKE_FAILED_RUN"; exit 1; }
python - "${OUT}/run" <<'EOF'
import json, sys
d = json.load(open(f"{sys.argv[1]}/latency.json")); m = d["_meta"]
assert m["query_aware"] is True and m["repeats"] == 2 and m["longbench_rev"].startswith("2e9ade51"), m
assert "host" in m and "slurm_job" in m                                    # L1/L9 self-describing
v = d["varrate_kr20"]["passage_retrieval_en"]
assert "rep0_mean_s" in v and "rep1_mean_s" in v and "rep0_std_s" in v      # L5/L6 per-repeat + dispersion
assert v["mean_gen_tokens"] >= 0 and "max_new_tokens" in v                  # L8 generation lengths
assert 0.0 < v["rep0_compress_frac"] < 1.0                                  # L3 fraction sane
s = d["_paired_summary"]["passage_retrieval_en"]["varrate_kr20"]
assert "ci95" in s and "overhead_pct" in s and "verdict" in s               # L6 paired CI
pe = json.load(open(f"{sys.argv[1]}/latency_per_example.json"))
assert len(pe["varrate_kr20"]["passage_retrieval_en"]["rep0"]) == 3         # per-example times stored (n=N-WARMUP)
print(f"  OK artifacts: meta+per-repeat+dispersion+gen-tokens+paired CI+per-example times")
print(f"  paired: varrate overhead {s['overhead_pct']:+.1f}% CI{s['ci95']} -> {s['verdict']}")
EOF

rm -rf "$OUT"
echo "LATENCY_SMOKE_ALL_OK"
