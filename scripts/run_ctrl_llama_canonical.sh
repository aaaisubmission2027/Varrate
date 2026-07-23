#!/bin/bash
#SBATCH --job-name=ctrl_ll_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL negative-controls rerun (Llama) -- fixes the ctrl-audit issues vs the original bfxa run
# (logs/ctrl_llama_20032837.out on the ablation branch):
#   env:    canonical HF_HOME + LONGBENCH_REV pin (runner enforces) + canonical kvpress + pytorch_fresh
#           (original: bfxa cache, drift-prone newest-snapshot glob, unpinned clone, blind-sourced .env).
#   basis:  canonical /path/to/team_workdir/pca_bases_llama31.pt, asserted to exist; NO recalibrate step.
#   press:  varrate_control_press.py re-based verbatim onto the sha-pinned code/varrate_press.py; runner
#           now FAILS on unknown signals instead of silently running mass under a control's tag.
#   stats:  RUN_DUMP_PEX=1 -> per-example dumps, so scripts/significance_ctrl_pex.py can run the PAIRED
#           bootstrap the published separation claims currently lack (original saved only stdout means).
#   scope:  BOTH regimes. AWARE reproduces tab:controls; AGNOSTIC closes the "does the salience story
#           survive prefix reuse?" gap (the position control inherently favors the appended question in
#           the aware regime -- the agnostic arm shows the contrast without that confound).
#
# ***ACID TEST*** (aware block; canonical committed results/llama_main/passage.json -- the branch author's run
# matched these EXACTLY, so the canonical env must too):
#     [pca_kr20]     passage_retrieval_en = 87.5   (n=200)
#     [varrate_kr20] passage_retrieval_en = 99.5   (n=200)
# Mismatch -> environment NOT canonical; fix before trusting the control rows.
set -e
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh
conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export PCA_BASES=/path/to/team_workdir/pca_bases_llama31.pt        # canonical basis -- no recalibration, ever
export LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5   # canonical snapshot (pinned in runner)
[ -f "$PCA_BASES" ] || { echo "MISSING canonical basis $PCA_BASES"; exit 1; }

REPO=/path/to/team_workdir/KV_compression
EVAL=/path/to/team_workdir/baselines/kvpress/evaluation             # canonical kvpress checkout (d689d7f)
PEX="router_run_pex_${SLURM_JOB_ID:-$$}.py"                  # unique per-job runner copy (concurrency-safe)
cp "$REPO/src/router_run_pex.py" "$EVAL/$PEX"
trap 'rm -f "$EVAL/$PEX"' EXIT                               # always clean up the per-job runner copy
cp "$REPO/src/varrate_control_press.py" "$EVAL/varrate_control_press.py"   # fixed import name; identical bytes
                                                             # across jobs, so concurrent cp is safe; NOT trap-removed
                                                             # (a sibling job may not have imported it yet)
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/ctrl_pex_llama
CFG="pca:0.20,varrate:0.20,varrate:0.20:shuffle,varrate:0.20:position"

echo "=== SMOKE (2%): exercise the control code paths + guard before the full run ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.20:shuffle,varrate:0.20:position" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke"                                        # discard the 2% smoke output

echo "=== AWARE (paper regime; ACID TEST -> pca/varrate passage must be 87.5 / 99.5) ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/aware"

echo "=== AGNOSTIC (new arm: controls without the question-at-the-end confound) ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/agnostic"
echo "CTRL_LL_CANONICAL_DONE"
