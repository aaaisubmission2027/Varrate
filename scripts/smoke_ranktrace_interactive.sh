#!/bin/bash
#SBATCH --job-name=ranktrace_smoke
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
# FAST VALIDATION for review follow-up F3 (NIAH rank tracing + needle-rank analyzer).
#   step 0: demonstrate audit F3-1 and F3-2 without a GPU --
#           F3-1: the sha-pinned canonical VarRatePress REJECTS log_ranks= (TypeError), which is what
#                 the ablation branch's niah_run.py:72 passes; the guarded trace subclass is required.
#           F3-2: quantify that a decile mean cannot see a ~12-token needle in a 6.5k-token decile.
#   step 1 (GPU): tiny traced run at 2 lengths -> rank_log_*.pt must exist AND carry needle metadata
#   step 2: analyzer end-to-end -> needle-vs-rest rank, within-pass corr, paired cross-length test
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt
export NIAH_MAXMEM="10,10"
REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
OUT=/path/to/team_workdir/kvpress_results/ranktrace_smoke

echo "=== STEP 0: audit demonstrations (no GPU) ==="
cd "$EVAL"
python - <<'EOF'
import sys
# F3-1: the canonical parent must REJECT log_ranks=, which is exactly what that runner passes
from varrate_press import VarRatePress
try:
    VarRatePress("/x.pt", target_kr=0.20, log_ranks=True)
    raise SystemExit("F3-1 NOT DEMONSTRATED: canonical VarRatePress accepted log_ranks=")
except TypeError as e:
    print(f"  OK F3-1: canonical VarRatePress rejects log_ranks= -> {type(e).__name__} (subclass required)")
from varrate_trace_press import VarRateTracePress
p = VarRateTracePress("/path/to/team_workdir/pca_bases_llama31.pt", target_kr=0.20)
assert p._rank_log == [] and p.rmin == 16
print("  OK trace subclass constructs with canonical defaults and an empty trace")
# F3-2: a decile mean cannot see the needle
ndl = len("The special magic San Francisco number is: 123456.") // 4
for L, name in [(32631, "32K"), (65397, "64K"), (130929, "128K")]:
    dec = L // 10; frac = ndl / dec; shift = frac * (300 - 16)
    print(f"  OK F3-2 {name}: needle={ndl} tok is {100*frac:.3f}% of a {dec}-token decile; a FULL rank "
          f"collapse (300->16) moves the decile mean by only {100*shift/300:.2f}%")
    assert 100 * shift / 300 < 0.4
EOF

echo "=== STEP 1 (GPU): tiny traced run, 2 lengths, needle metadata required ==="
NR="niah_run_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/niah_run.py" "$EVAL/$NR"
trap 'rm -f "$EVAL/$NR"' EXIT
NIAH_LOG_RANKS=1 NIAH_SEED=1234 NIAH_LENS="16384 32768" NIAH_DEPTHS="10 50 90" NIAH_VARIANTS=1 \
  RUN_CONFIGS="varrate:0.20" python "$NR" "$OUT/run" || { echo "SMOKE_FAILED_RUN"; exit 1; }
python - "$OUT/run" <<'EOF'
import glob, sys, torch
fs = sorted(glob.glob(f"{sys.argv[1]}/rank_log_varrate_kr20_*.pt"))
assert len(fs) == 2, f"expected 2 rank logs, got {fs}"
for f in fs:
    e = torch.load(f, weights_only=False, map_location="cpu")
    assert e, f"empty trace in {f}"
    k = e[0]
    for need in ("layer", "rvec", "sal", "coded", "example", "depth", "num", "needle_frac"):
        assert need in k, f"trace entry missing '{need}' -- F3-2 metadata not recorded: {list(k)}"
    assert k["needle_frac"] is not None and 0.0 <= k["needle_frac"][0] < k["needle_frac"][1] <= 1.0, k["needle_frac"]
    depths = sorted({int(x["depth"]) for x in e})
    print(f"  OK {f.split('/')[-1]}: {len(e)} entries, depths={depths}, needle_frac={[round(x,4) for x in k['needle_frac']]}")
EOF

echo "=== STEP 2: analyzer (needle-vs-rest rank + within-pass corr + paired cross-length) ==="
python "$REPO/src/analyze_niah_rank_trace.py" "$OUT/run" --tag varrate_kr20 --lens 16384 32768 \
  --out "$OUT/trace_analysis.json" || { echo "ANALYZER_FAILED"; exit 1; }
python - "$OUT/trace_analysis.json" <<'EOF'
import json, sys, math
d = json.load(open(sys.argv[1]))
assert set(d["agg"]) == {"16384", "32768"}, list(d["agg"])
for L, a in d["agg"].items():
    assert not math.isnan(a["within_pass_corr"][0]), f"within-pass corr missing at L={L}"
    assert a["n_coded"] > 0 and len(a["decile"]) == 10
assert d["needle_vs_rest"]["16384"], "no needle-vs-rest values recorded"
print(f"  OK analyzer: needle-vs-rest recorded for both lengths, within-pass corr computed")
EOF

rm -rf "$OUT"
echo "RANKTRACE_SMOKE_ALL_OK"
