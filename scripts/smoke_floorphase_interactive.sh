#!/bin/bash
#SBATCH --job-name=floorphase_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION for review follow-up F5 (floor phase boundary).
#   step 0 (no GPU): the closed-form threshold, and the tag-collision hazard that dictated integer
#                    budgets; assert the derivation reproduces the already-measured regimes.
#   step 1 (GPU): ONE budget each side of the predicted transition (KR8 slack / KR6 binding) at 2%,
#                 tracing ranks -- the cheapest run that can actually falsify the prediction.
#   step 2: the analyzer must recover BOTH regimes and report the prediction as held.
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
OUT=/path/to/team_workdir/kvpress_results/floorphase_smoke

echo "=== STEP 0: closed-form threshold + tag-collision hazard ==="
python - <<'EOF'
import sys
sys.path.insert(0, "/path/to/team_workdir/KV_compression/src")
from analyze_floor_phase import predicted_kappa_star
# waterfill saturates when B <= n_coded*rmin; check the derivation against measured regimes
for L, lo, hi in [(8000, 7.5, 8.0), (13000, 7.2, 7.7), (16000, 7.1, 7.6)]:
    ks = 100 * predicted_kappa_star(L, 16)
    assert lo <= ks <= hi, (L, ks)
    print(f"  L={L:>6}: predicted kappa* = {ks:.2f}%")
ks13 = 100 * predicted_kappa_star(13000, 16)
assert 10 > ks13 and 5 < ks13, ks13
print(f"  OK derivation: kappa* ~{ks13:.1f}% is bracketed by the measured regimes "
      f"(KR10 slack at 0.007-0.011%, KR5 saturated at 100%)")
# the hazard that forced integer budgets: the press tags with int(kr*100)
assert int(0.075*100) == int(0.07*100) == 7, "fractional budgets no longer collide?"
assert int(round(0.075*100)) == 8 != int(0.075*100)
print("  OK tag hazard: 0.075 and 0.07 BOTH tag varrate_kr7, and round() disagrees with int() "
      "-> integer budgets only")
# and the regimes the smoke will test
for kr, exp in ((0.08, "slack"), (0.06, "binding")):
    pred = "binding" if kr <= predicted_kappa_star(13000, 16) else "slack"
    assert pred == exp, (kr, pred, exp)
    print(f"  OK KR={kr}: predicted {pred}")
EOF

PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cp "$REPO/src/varrate_trace_press.py" "$EVAL/varrate_trace_press.py"
cd "$EVAL"

echo "=== STEP 1 (GPU): one budget each side of the predicted transition, 2%, traced ==="
for KR in 0.08 0.06; do
  TAG=kr$(python3 -c "print(int($KR*100))")
  QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:${KR}" \
    RUN_FRACTION=0.02 RUN_LOG_RANKS=1 python "$PEX" "$OUT/$TAG" \
    || { echo "SMOKE_FAILED at KR=$KR"; exit 1; }
  ls "$OUT/$TAG"/rank_log_varrate_${TAG}_*.pt >/dev/null || { echo "NO TRACE for $TAG"; exit 1; }
  echo "  traced $TAG"
done

echo "=== STEP 2: analyzer must recover both regimes and confirm the prediction ==="
python "$REPO/src/analyze_floor_phase.py" --rmin 16 --out "$OUT/analysis.json" \
  --point 0.08="$OUT/kr8" --point 0.06="$OUT/kr6" || { echo "ANALYZER_FAILED"; exit 1; }
python - "$OUT/analysis.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); pts = {p["kr"]: p for p in d["points"]}
assert set(pts) == {0.08, 0.06}, list(pts)
hi, lo = pts[0.08], pts[0.06]
assert not hi["observed_binding"], f"KR8 should be slack, got {hi['floored_pct']:.3f}%"
assert lo["observed_binding"], f"KR6 should be BINDING, got {lo['floored_pct']:.3f}%"
assert hi["prediction_held"] and lo["prediction_held"]
print(f"  OK KR8 slack ({hi['floored_pct']:.3f}%, ~construction baseline) and "
      f"KR6 BINDING ({lo['floored_pct']:.1f}%) -- closed-form prediction held at both")
EOF

rm -rf "$OUT"
echo "FLOORPHASE_SMOKE_ALL_OK"
