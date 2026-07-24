#!/bin/bash
#SBATCH --job-name=floor_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION ONLY (interactive partition, <1h): proves the floor-ablation fixes on a GPU node
# before run_floor_llama_canonical.sh is submitted.
#   step 0: trace-press guard + old-parser bug demo (plain VarRatePress rejects log_ranks kwarg = audit #3b)
#   step 1: POSITIVE 2% run -- `varrate:0.10:mass:waterfill:rmin0:s64` must produce tag
#           varrate_rmin0_s64_kr10 (audit #3a fix), dump a rank trace (#1), and analyze_rank_dist.py
#           must consume it end-to-end (#1/#7/#8)
#   step 2: NEGATIVE run -- `varrate:0.20:mass:waterfill:bogus` MUST FAIL (strict field guard)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cp "$REPO/src/varrate_trace_press.py" "$EVAL/varrate_trace_press.py"
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/floor_smoke_interactive

echo "=== STEP 0: trace-press guard + audit-#3b demonstration ==="
python - <<'EOF'
from varrate_trace_press import VarRateTracePress
from varrate_press import VarRatePress
# trace press: canonical defaults + overrides + trace plumbing intact
p = VarRateTracePress("/path/to/team_workdir/pca_bases_llama31.pt", target_kr=0.10, rmin=0, stride=64)
assert (p.rmin, p.stride, p.compression_ratio) == (0, 64, 0.9) and p._rank_log == []
print("  OK construct: trace press, rmin/stride overrides honored, empty trace")
for bad in ("fisher", "shuffle", "position"):
    try: VarRateTracePress("/x.pt", signal=bad); raise SystemExit(f"GUARD FAILED for {bad}")
    except AssertionError: pass
print("  OK guard: trace press rejects fisher/shuffle/position")
# audit #3b, demonstrated: the sha-pinned parent CANNOT take log_ranks -- tracing NEEDS the subclass
try:
    VarRatePress("/x.pt", log_ranks=True); raise SystemExit("EXPECTED TypeError missing")
except TypeError:
    print("  OK #3b confirmed: plain VarRatePress rejects log_ranks (TypeError) -- subclass required")
EOF

echo "=== STEP 1 (POSITIVE): rmin0:s64 parsing + trace dump + analyzer, end-to-end on 2% ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.10:mass:waterfill:rmin0:s64" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 RUN_LOG_RANKS=1 python "$PEX" "${OUT}/pos" \
  || { echo "SMOKE_FAILED_POSITIVE"; exit 1; }
grep -q "\[varrate_rmin0_s64_kr10\]" "${OUT}/pos/results.json" || ls "${OUT}/pos/" # tag check via artifacts:
[ -f "${OUT}/pos/pex_varrate_rmin0_s64_kr10_passage_retrieval_en.json" ] || { echo "TAG_PARSE_FAILED (audit #3a fix broken)"; exit 1; }
[ -f "${OUT}/pos/rank_log_varrate_rmin0_s64_kr10_passage_retrieval_en.pt" ] || { echo "TRACE_DUMP_FAILED"; exit 1; }
echo "  OK tag varrate_rmin0_s64_kr10 + rank trace dumped"
python "$REPO/scripts/analyze_rank_dist.py" "${OUT}/pos" --base-tag varrate_rmin0_s64_kr10 --rmin 0 \
  --out "${OUT}/pos/rank_dist.png" || { echo "ANALYZER_FAILED"; exit 1; }
echo "  OK analyzer consumed the canonical trace (floor%% + deciles + within-pass corr printed above)"

echo "=== STEP 2 (NEGATIVE): unknown field must FAIL loudly ==="
if QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.20:mass:waterfill:bogus" \
   RUN_FRACTION=0.02 python "$PEX" "${OUT}/neg" 2> "${OUT}_neg.err"; then
  echo "GUARD_FAILED: bogus field was accepted"; exit 1
fi
grep -q "unknown varrate field" "${OUT}_neg.err" && echo "  OK strict guard: 'bogus' rejected with clear error" \
  || { echo "GUARD_FAILED: wrong error"; tail -3 "${OUT}_neg.err"; exit 1; }

rm -rf "$OUT" "${OUT}_neg.err"
echo "FLOOR_SMOKE_ALL_OK"
