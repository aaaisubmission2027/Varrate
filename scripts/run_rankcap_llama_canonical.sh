#!/bin/bash
#SBATCH --job-name=rankcap_ll_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL basis-rank-cap sweep (tab:rankcap). R in {256,512,1024,2048} @ KR20, query-agnostic, 3 tasks.
# Fixes per the rankcap audit:
#   R1: uses the FIXED calibrate_pca.py (now honors CALIB_MAXRANK) to build the R=2048 basis -- main's
#       calibrator previously hardcoded 1024, which would silently degrade R=2048 -> R=1024.
#   R2: runs through the ported VarRateRankPress (guarded mass/random) via router_run_pex.py's new R<N>
#       routing.  R3: the FIXED verifier checks true subspace alignment AND that the basis was actually
#       extended (>1024 rows/layer) before the R=2048 arm is trusted.
#   R5/R7: canonical env, pinned snapshot, self-describing pex artifacts.
#   R6: ACID is the CANONICAL floor varrate_kr20, NOT the paper's appendix-basis numbers.
#   R8/R9: smoke discarded; robust incremental results.
# Regime: query-AWARE. The paper states tab:rankcap is query-aware (TechnicalAppendix.tex:1111,
# "Llama-3.1-8B, query-aware, the same 3-task subset used in Appendix app:floor"), and app:floor is
# itself aware. My first run set QUERY_AWARE=0 on the mistaken belief that the floor ablation it
# cross-checks was agnostic; those numbers are internally valid (the R1024 no-op reproduced the
# canonical AGNOSTIC varrate_kr20 exactly: 98.0/29.95/30.06) but cannot replace tab:rankcap.
#
# ***ACID TEST*** (R=1024 is a mathematical no-op -> must reproduce the canonical floor job's KR20 cells,
# job 20441586, same env/basis):
#     [varrate_R1024_kr20] passage/gov/musique = 99.5 / 30.45 / 31.97
# (NOT the paper's 99.5/30.04/31.76 -- those are that appendix basis. If 30.04/31.76 appear, wrong basis.)
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5
ORIG=/path/to/team_workdir/pca_bases_llama31.pt                     # canonical basis (R<=1024 arms)
EXT=/path/to/team_workdir/pca_bases_llama31_r2048.pt                # extended basis (R=2048 arm)
[ -f "$ORIG" ] || { echo "MISSING canonical basis $ORIG"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT
cp "$REPO/src/varrate_rank_press.py" "$EVAL/varrate_rank_press.py"          # fixed import name; identical bytes across jobs
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/rankcap_pex_llama_aware

# --- build the extended-rank basis for R=2048, if absent (R1 fix makes CALIB_MAXRANK actually take) ---
if [ ! -f "$EXT" ]; then
  echo "=== CALIBRATING EXTENDED-RANK (2048) BASIS -- canonical config, CALIB_MAXRANK=2048 ==="
  CALIB_OUT="$EXT" CALIB_MAXRANK=2048 python "$REPO/src/calibrate_pca.py" || { echo "CALIB_R2048_FAILED"; exit 1; }
fi
echo "=== VERIFYING extended basis: true subspace alignment + actually-extended guard ==="
python "$REPO/scripts/verify_rank2048_basis.py" "$ORIG" "$EXT" || { echo "VERIFY_R2048_FAILED"; exit 1; }

echo "=== SMOKE (2%): R256/R512/R1024 on ORIG + R2048 on EXT ==="
PCA_BASES="$ORIG" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20:mass:waterfill:R256,varrate:0.20:mass:waterfill:R1024" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
PCA_BASES="$EXT" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" \
  RUN_CONFIGS="varrate:0.20:mass:waterfill:R2048" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke_r2048" || { echo "SMOKE_R2048_FAILED"; exit 1; }
rm -rf "${OUT}/smoke" "${OUT}/smoke_r2048"                   # R8: discard smoke output

echo "=== R256/R512/R1024 on the canonical basis (ACID -> R1024 = 99.5/30.45/31.97) ==="
PCA_BASES="$ORIG" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" \
  RUN_CONFIGS="varrate:0.20:mass:waterfill:R256,varrate:0.20:mass:waterfill:R512,varrate:0.20:mass:waterfill:R1024" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/main"

echo "=== R2048 on the extended basis (the no-cap ceiling; genuinely rank-2048, not a degenerate R1024) ==="
# SEPARATE dir: router_run_pex.py starts results={} per process, so writing R2048 into ${OUT}/main would
# OVERWRITE the R256/512/1024 results.json. pex_*.json are per-tag and never collide, but results.json
# would lose 3 arms. Keep the runs in their own dirs; the per-tag pex dumps are the source of truth.
PCA_BASES="$EXT" QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" \
  RUN_CONFIGS="varrate:0.20:mass:waterfill:R2048" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/main_r2048"

echo "=== combine results.json for convenience (R9: robust -- never aborts if one arm is missing) ==="
python - "${OUT}/main" "${OUT}/main_r2048" "${OUT}/results_combined.json" <<'PY' || echo "combine skipped (non-fatal)"
import json, sys, os
out = {}
for d in sys.argv[1:3]:
    f = os.path.join(d, "results.json")
    if os.path.exists(f):
        out.update(json.load(open(f)))
json.dump(out, open(sys.argv[3], "w"), indent=2)
print("COMBINED ->", sys.argv[3], "| arms:", sorted(out))
PY
echo "RANKCAP_LL_CANONICAL_DONE"
