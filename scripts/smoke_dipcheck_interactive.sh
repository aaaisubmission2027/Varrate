#!/bin/bash
#SBATCH --job-name=dipcheck_smoke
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
# FAST VALIDATION for review follow-up F1 (analyze_niah_scaling.py). The only NEW code here is the
# analyzer (pure stdlib); the runner/worker are already GPU-proven by 5 completed NIAH slices.
#   step 0: statistics unit tests with KNOWN answers (McNemar exact, Wilson, Holm, paired bootstrap)
#           + a demonstration that the ORIGINAL vs-rest z-test flags every length as "significant"
#   step 1: analyzer end-to-end on the REAL canonical seed-1234 dumps (n=75, 4 lengths, production data)
#   step 2 (GPU): a fresh seed (5678) at 2 short lengths, tiny n -> proves a NEW seed produces dumps
#           that pair correctly (fingerprint match) and flow through the analyzer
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
R=/path/to/team_workdir/kvpress_results/niah_canonical
OUT=/path/to/team_workdir/kvpress_results/dipcheck_smoke

echo "=== STEP 0: statistics unit tests (known answers) ==="
python - <<'EOF'
import sys, math
sys.path.insert(0, "/path/to/team_workdir/KV_compression/src")
from analyze_niah_scaling import mcnemar_exact, wilson_ci, holm, paired_boot_ci
# McNemar exact: b=10,c=0 -> p = 2*(1/2^10) = 0.001953125 exactly
assert abs(mcnemar_exact(10, 0) - 2*(0.5**10)) < 1e-12, mcnemar_exact(10, 0)
assert mcnemar_exact(0, 0) == 1.0                      # no discordant pairs -> no evidence
assert abs(mcnemar_exact(5, 5) - 1.0) < 1e-9           # perfectly balanced -> p=1
assert mcnemar_exact(20, 3) < 0.001                    # lopsided -> strongly significant
print(f"  OK McNemar exact: b10/c0 p={mcnemar_exact(10,0):.6f}, b5/c5 p={mcnemar_exact(5,5):.3f}, b20/c3 p={mcnemar_exact(20,3):.2e}")
# Wilson: at 75/75 the interval must stay <=1 and be strictly below 1 (never the degenerate [1,1])
lo, hi = wilson_ci(75, 75); assert hi <= 1.0 and lo < 1.0 and lo > 0.94, (lo, hi)
print(f"  OK Wilson at 100% (75/75): [{100*lo:.1f},{100*hi:.1f}] -- bounded, not degenerate")
# Holm: monotone, >= raw, capped at 1
raw = [0.001, 0.02, 0.03, 0.5]; adj = holm(raw)
assert all(a >= r for a, r in zip(adj, raw)) and adj == sorted(adj) and max(adj) <= 1.0, adj
assert abs(adj[0] - 0.004) < 1e-9                       # 4 * 0.001
print(f"  OK Holm: raw={raw} -> adj={[round(a,4) for a in adj]}")
# paired bootstrap: identical arms -> CI must straddle 0; A always better -> CI strictly > 0
lo0, hi0 = paired_boot_ci([(1.0, 1.0)]*50 + [(0.0, 0.0)]*50); assert lo0 <= 0 <= hi0, (lo0, hi0)
lo1, hi1 = paired_boot_ci([(1.0, 0.0)]*40 + [(1.0, 1.0)]*10); assert lo1 > 0, (lo1, hi1)
print(f"  OK paired bootstrap: identical arms CI[{lo0:.1f},{hi0:.1f}] straddles 0; A-better CI[{lo1:.1f},{hi1:.1f}] excludes 0")
# THE AUDIT POINT (F1-1): the original's "length vs all OTHER lengths pooled" null, on the real shape
def two_prop(x1,n1,x2,n2):
    p=(x1+x2)/(n1+n2); se=math.sqrt(p*(1-p)*(1/n1+1/n2))
    z=(x1/n1-x2/n2)/se; return z, 2*(1-0.5*(1+math.erf(abs(z)/math.sqrt(2))))
cells={16384:(75,75), 32768:(52,75), 65536:(36,75), 131072:(75,75)}   # canonical snapkv shape
flagged=[]
for L,(x,n) in cells.items():
    xr=sum(v[0] for k,v in cells.items() if k!=L); nr=sum(v[1] for k,v in cells.items() if k!=L)
    z,p=two_prop(x,n,xr,nr)
    if p<0.05: flagged.append((L, "HIGHER" if z>0 else "LOWER", p))
print(f"  OK F1-1 demonstrated: vs-rest null flags {len(flagged)}/4 lengths as significant, incl. "
      f"{[f'{L//1024}K {d}' for L,d,_ in flagged if d=='HIGHER']} -- an artifact, not a finding")
assert len(flagged) == 4
EOF

echo "=== STEP 1: analyzer on the REAL canonical seed-1234 dumps (n=75, 4 lengths) ==="
python "$REPO/src/analyze_niah_scaling.py" --out "$OUT/seed1234_only.json" \
  --group llama="$R/main_full,$R/main_snapkv,$R/main_varrate" || { echo "ANALYZER_FAILED"; exit 1; }

echo "=== STEP 2 (GPU): fresh seed 5678, 2 short lengths, tiny n -> pairing must hold ==="
NR="niah_run_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/niah_run.py" "$EVAL/$NR"
trap 'rm -f "$EVAL/$NR"' EXIT
cd "$EVAL"
NIAH_SEED=5678 NIAH_LENS="16384 32768" NIAH_DEPTHS="10 50 90" NIAH_VARIANTS=1 \
  RUN_CONFIGS="full,varrate:0.20" python "$NR" "$OUT/s5678" || { echo "SMOKE_FAILED_RUN"; exit 1; }
python "$REPO/src/analyze_niah_scaling.py" --pairs 32768:16384 --out "$OUT/s5678_analysis.json" \
  --group llama="$OUT/s5678" || { echo "ANALYZER_FAILED_FRESH_SEED"; exit 1; }
python - "$OUT/s5678_analysis.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
tests = d["tests"]["llama"]
assert tests, "no paired tests produced on the fresh seed -- pairing failed"
for t in tests:
    assert t["warn"] is None, f"pairing warning on fresh seed: {t['warn']}"
    assert t["n_pairs"] == 3, t          # 1 variant x 3 depths
    assert t["seeds"] and t["seeds"][0].startswith("5678"), t["seeds"]
print(f"  OK fresh seed 5678: {len(tests)} paired test(s), fingerprint-verified, seed recorded in provenance")
EOF

rm -rf "$OUT"
echo "DIPCHECK_SMOKE_ALL_OK"
