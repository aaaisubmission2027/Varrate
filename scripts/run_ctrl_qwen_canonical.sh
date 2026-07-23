#!/bin/bash
#SBATCH --job-name=ctrl_qw_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL negative-controls rerun (Qwen) -- fixes the ctrl-audit issues vs the original bfxa run
# (logs/ctrl_qwen_20032853.out on the ablation branch). Same fix set as the Llama script, PLUS:
#   basis:  the original SELF-CALIBRATED a fresh bfxa Qwen basis in-job (measured effect <=0.5 on the
#           overlap cells -- e.g. its varrate-passage 99.5 vs canonical 100.0, which is the value the
#           paper table inherited). This run uses the canonical /path/to/team_workdir/pca_bases_qwen.pt and
#           has NO calibrate-if-missing branch (that branch silently reused whatever file existed).
#
# ***ACID TEST*** (aware block; canonical committed results/qwen_main/musique.json + passage.json):
#     [pca_kr20]     musique              =  8.6    (n=200)
#     [varrate_kr20] musique              = 28.68   (n=200)
#     [varrate_kr20] passage_retrieval_en = 100.0   (n=200)   <- the branch author's fresh basis gave 99.5 here;
#                                                                canonical basis must restore 100.0
# Mismatch -> environment/basis NOT canonical; fix before trusting the control rows.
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
cp "$REPO/src/varrate_control_press.py" "$EVAL/varrate_control_press.py"   # fixed import name; identical bytes
                                                             # across jobs, so concurrent cp is safe; NOT trap-removed
                                                             # (a sibling job may not have imported it yet)
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/ctrl_pex_qwen
CFG="pca:0.20,varrate:0.20,varrate:0.20:shuffle,varrate:0.20:position"

echo "=== SMOKE (2%): exercise the control code paths + guard before the full run ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.20:shuffle,varrate:0.20:position" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke"                                        # discard the 2% smoke output

echo "=== AWARE (paper regime; ACID TEST -> pca/varrate musique 8.6 / 28.68, varrate passage 100.0) ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/aware"

echo "=== AGNOSTIC (new arm: controls without the question-at-the-end confound) ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/agnostic"
echo "CTRL_QW_CANONICAL_DONE"
