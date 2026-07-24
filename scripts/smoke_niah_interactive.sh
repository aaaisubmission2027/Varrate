#!/bin/bash
#SBATCH --job-name=niah_smoke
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
# FAST VALIDATION ONLY (interactive partition, <1h): proves the canonical NIAH runner on GPU before the
# 36h main job is submitted.
#   step 0: metric + seed-policy unit tests (pure python; regex kept in sync with src/niah_run.py)
#   step 1: NEGATIVE -- a bogus NIAH_HAYSTACK_REV must abort BEFORE any model load, with no fallback (R1)
#   step 2: POSITIVE -- offline pinned haystack + 16K mini-run on the 2-GPU shard: dumps, metadata, CI line
#   step 3: 128K STRICT prefill x2 (full+VarRate) -- the shard-fits-128K proof (R2 path exercised as strict)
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
NR="niah_run_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/niah_run.py" "$EVAL/$NR"
trap 'rm -f "$EVAL/$NR"' EXIT
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/niah_smoke_interactive

echo "=== STEP 0: metric + seed-policy unit tests ==="
python - <<'EOF'
import re
_SEP = re.compile(r"(?<=\d)[\s,\.\-]+(?=\d)")                 # keep in sync with src/niah_run.py
def hit(pred, num): return 1.0 if str(int(num)) in _SEP.sub("", (pred or "")) else 0.0
assert hit("The special magic number is: 915965.", 915965) == 1.0
assert hit("it is 915,965 obviously", 915965) == 1.0          # comma grouping
assert hit("915 965", 915965) == 1.0                          # space split
assert hit("915 - 965", 915965) == 1.0                        # separator RUN between digits
assert hit("415.", 915965) == 0.0                             # the truncation quirk stays a miss
assert hit(None, 915965) == 0.0                               # None-safe
assert hit("the year 2024 was 915966 not it", 915965) == 0.0  # near-miss digitstring stays a miss
print("  OK metric: separator-run normalization, truncation miss, None-safe")
def seed_for(env, L): return 20260710 + L if env == "perlen" else int(env)
assert seed_for("1234", 65536) == 1234 and seed_for("1234", 131072) == 1234       # fixed = controlled protocol
assert seed_for("perlen", 65536) == 20326246 and seed_for("perlen", 131072) == 20391782  # legacy per-length
print("  OK seed policy: default fixed across lengths; perlen restores legacy")
EOF

echo "=== STEP 1 (NEGATIVE): bogus haystack revision must abort fast, no fallback ==="
if NIAH_HAYSTACK_REV=00000000deadbeef00000000deadbeef00000000 NIAH_LENS="16384" NIAH_DEPTHS="50" \
   NIAH_VARIANTS=1 RUN_CONFIGS="full" python "$NR" "${OUT}/neg" 2> "${OUT}_neg.err"; then
  echo "R1_GUARD_FAILED: bogus revision was accepted"; exit 1
fi
grep -q "pinned haystack" "${OUT}_neg.err" && echo "  OK R1: bogus revision rejected, no silent fallback" \
  || { echo "R1_GUARD_FAILED: wrong error"; tail -5 "${OUT}_neg.err"; exit 1; }

echo "=== STEP 2 (POSITIVE): offline pinned haystack + 16K mini-run on the shard ==="
NIAH_LENS="16384" NIAH_DEPTHS="50" NIAH_VARIANTS=2 RUN_CONFIGS="full,snapkv:0.20,varrate:0.20" \
  python "$NR" "${OUT}/pos" || { echo "SMOKE_FAILED_16K"; exit 1; }
python - "$OUT/pos" <<'EOF'
import json, sys, glob, os
d = sys.argv[1]; j = json.load(open(f"{d}/results.json"))
m = j["_meta"]
assert m["haystack_rev"].startswith("43e65341") and m["seed_env"] == "1234" and m["maxmem"] == "10,10", m
assert j["full"]["16384"]["seed"] == 1234 and "n_excluded" in j["full"]["16384"]
assert len(glob.glob(f"{d}/pred_*_16384.json")) == 3                      # dumps default-ON for all 3 arms
print("  OK R4/R6/R7: metadata self-described, seeds recorded, dumps written")
EOF

echo "=== STEP 3: 128K STRICT prefill x2 on the 2-GPU shard (OOM would crash here) ==="
NIAH_LENS="131072" NIAH_DEPTHS="50" NIAH_VARIANTS=1 RUN_CONFIGS="full,varrate:0.20" \
  python "$NR" "${OUT}/pos128" || { echo "SMOKE_FAILED_128K (shard does not fit)"; exit 1; }

rm -rf "$OUT" "${OUT}_neg.err"
echo "NIAH_SMOKE_ALL_OK"
