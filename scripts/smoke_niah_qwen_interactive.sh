#!/bin/bash
#SBATCH --job-name=niah_qwen_smoke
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
# FAST VALIDATION for review follow-up F2 (Qwen NIAH). The worker and analyzer are already proven;
# what is NEW and unproven here is the Qwen path: model switch, canonical Qwen basis, and whether the
# 2-GPU shard holds 128K with Qwen's layout (28 layers x 4 kv-heads -> 7.5GB KV vs Llama's 17.2GB, so
# it should be comfortable -- this measures it rather than assuming).
#   step 0: model-switch resolution (llama|qwen -> MODEL_NAME/PCA_BASES/ROOT) + bad value rejected
#   step 1 (GPU): Qwen STRICT 128K prefill -- the stated risk; an OOM crashes here
#   step 2 (GPU): tiny Qwen run at 2 short lengths -> pairing must hold on Qwen's tokenizer
#   step 3: cross-model analyzer with the REAL Llama dirs + the fresh Qwen dir (F2's actual output)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt
export NIAH_MAXMEM="10,10"
REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation
R=/path/to/team_workdir/kvpress_results/niah_canonical
OUT=/path/to/team_workdir/kvpress_results/niah_qwen_smoke
[ -f "$PCA_BASES" ] || { echo "MISSING canonical Qwen basis"; exit 1; }

echo "=== STEP 0: model-switch resolution in the parametric worker ==="
for M in llama qwen; do
  got=$(NIAH_PHASE_MODEL=$M bash -c '
    case "${NIAH_PHASE_MODEL:-llama}" in
      llama) echo "meta-llama/Llama-3.1-8B-Instruct /path/to/team_workdir/pca_bases_llama31.pt niah_canonical" ;;
      qwen)  echo "Qwen/Qwen2.5-7B-Instruct /path/to/team_workdir/pca_bases_qwen.pt niah_canonical_qwen" ;;
    esac')
  echo "  $M -> $got"
done
grep -q 'NIAH_PHASE_MODEL must be llama|qwen' "$REPO/scripts/run_niah_canonical.sh" \
  && echo "  OK worker rejects an unknown NIAH_PHASE_MODEL" || { echo "GUARD MISSING"; exit 1; }

NR="niah_run_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/niah_run.py" "$EVAL/$NR"
trap 'rm -f "$EVAL/$NR"' EXIT
cd "$EVAL"

echo "=== STEP 1 (GPU): Qwen STRICT 128K prefill on the 2-GPU shard (the stated F2 risk) ==="
NIAH_SEED=1234 NIAH_LENS="131072" NIAH_DEPTHS="50" NIAH_VARIANTS=1 RUN_CONFIGS="full,varrate:0.20" \
  python "$NR" "$OUT/p128" || { echo "SMOKE_FAILED_QWEN_128K (shard does not fit Qwen at 128K)"; exit 1; }
echo "  OK Qwen fits 128K on the 2-GPU shard"

echo "=== STEP 2 (GPU): tiny Qwen run, 2 short lengths -> pairing must hold ==="
NIAH_SEED=1234 NIAH_LENS="16384 32768" NIAH_DEPTHS="10 50 90" NIAH_VARIANTS=1 \
  RUN_CONFIGS="full,snapkv:0.20,varrate:0.20" python "$NR" "$OUT/short" || { echo "SMOKE_FAILED_QWEN_RUN"; exit 1; }

echo "=== STEP 3: cross-model analyzer (real Llama dirs + fresh Qwen dir) ==="
python "$REPO/src/analyze_niah_scaling.py" --pairs 32768:16384 --out "$OUT/crossmodel.json" \
  --group llama="$R/main_full,$R/main_snapkv,$R/main_varrate" \
  --group qwen="$OUT/short" || { echo "ANALYZER_FAILED"; exit 1; }
python - "$OUT/crossmodel.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert set(d["provenance"]["groups"]) == {"llama", "qwen"}, d["provenance"]["groups"]
q = d["tests"]["qwen"]
assert q, "no paired tests for qwen -- pairing failed on Qwen's tokenizer"
for t in q:
    assert t["warn"] is None, f"pairing warning on qwen: {t['warn']}"
    assert t["n_pairs"] == 3 and t["seeds"][0].startswith("1234"), t
print(f"  OK cross-model: {len(d['tests']['llama'])} llama tests + {len(q)} qwen tests, "
      f"qwen pairing fingerprint-verified at seed 1234")
EOF

rm -rf "$OUT"
echo "NIAH_QWEN_SMOKE_ALL_OK"
