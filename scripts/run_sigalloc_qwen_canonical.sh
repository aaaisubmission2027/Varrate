#!/bin/bash
#SBATCH --job-name=sigalloc_qw_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL signal+allocation rerun (Qwen) -- regenerates ALL of tab:qwensig in the canonical env.
# Fixes vs the original bfxa runs (fisher_qw_20100205.out, mfix_qw_20102660.out on the ablation branch):
#   basis:  the originals ran on the FRESH bfxa-recalibrated pca_bases_qwen.pt (the ctrl job created it);
#           mass/flat rows inherited its <=0.5 deltas (e.g. 99.5 vs canonical 100.0 passage) and the
#           random/fisher/fixed arms have NO canonical counterpart anywhere. This run uses the canonical
#           /path/to/team_workdir/pca_bases_qwen.pt for every arm.
#   COUPLING: tab:qwensig currently agrees with tab:controls only because both came from the same bfxa
#           runs. The canonical ctrl rerun moves tab:controls' flat/mass rows -- THIS job must land in the
#           same batch or the two appendix tables will print different numbers for identical cells.
#   press/env/stats/scope: same fix set as the Llama script (guarded fisher port, pinned snapshot,
#           RUN_DUMP_PEX=1 paired stats, BOTH regimes explicit).
#
# ***ACID TEST*** (aware block; canonical committed results/qwen_main):
#     [pca_kr20]     musique              =  8.6    (musique.json)
#     [varrate_kr20] musique              = 28.68   (musique.json)
#     [varrate_kr20] passage_retrieval_en = 100.0   (passage.json)  <- bfxa fresh basis gave 99.5; the
#                                                                      canonical basis must restore 100.0
# Mismatch -> environment/basis NOT canonical; fix before trusting the fisher/fixed/random cells.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_qwen.pt            # canonical basis -- NO in-job calibration
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5   # canonical snapshot (pinned in runner)
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"                  # unique per-job runner copy (concurrency-safe)
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT                               # always clean up the per-job runner copy
cp "$REPO/src/varrate_fisher_press.py" "$EVAL/varrate_fisher_press.py"     # fixed import name; identical bytes
                                                             # across jobs -> concurrent cp safe; NOT trap-removed
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/sigalloc_pex_qwen
CFG="pca:0.20,varrate:0.20:random,varrate:0.20,varrate:0.20:fisher,varrate:0.20:mass:fixed"

echo "=== SMOKE (2%): fisher + fixed code paths on Qwen (GQA 4-KV-head) before the full run ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.20:fisher,varrate:0.20:mass:fixed" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke"                                        # discard the 2% smoke output

echo "=== AWARE (paper regime; ACID -> pca/varrate musique 8.6/28.68, varrate passage 100.0) ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/aware"

echo "=== AGNOSTIC (new arm: signal/alloc axes in the prefix-reuse regime) ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/agnostic"
echo "SIGALLOC_QW_CANONICAL_DONE"
