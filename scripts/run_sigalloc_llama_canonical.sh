#!/bin/bash
#SBATCH --job-name=sigalloc_ll_canon
#SBATCH --account=bdjd-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/team_workdir/KV_compression/logs/%x_%j.out
#SBATCH --error=/path/to/team_workdir/KV_compression/logs/%x_%j.err
#
# CANONICAL signal+allocation rerun (Llama) -- the §5 axis (flat/random/mass/fisher/fixed) in the canonical
# env with per-example dumps. Fixes vs the original bfxa runs (abl_fisher_bfxa_*.out on the ablation branch):
#   env:    canonical HF_HOME + LONGBENCH_REV pin + canonical kvpress + pytorch_fresh + canonical basis.
#   press:  fisher runs via the guarded canonical port (varrate_fisher_press.py; sha-pinned parent untouched);
#           the runner FAILS on unknown signals instead of silently running mass under an ablation's tag.
#   stats:  RUN_DUMP_PEX=1 -> paired bootstrap via scripts/significance_sigalloc_pex.py (the published
#           tie/beat claims currently rest on unpaired CI eyeballing).
#   cells:  adds the Llama MUSIQUE cells for random/fixed, which exist canonically nowhere -- the appendix
#           sentence "Llama's one point in fixed-split's favor" cites a bfxa-only musique cell (33.42 vs
#           31.76, inside +-6 CIs); this run produces its canonical, paired-testable replacement.
#   scope:  BOTH regimes, QUERY_AWARE explicit.
#
# ***ACID TEST*** (aware block; canonical committed results/llama_main + results/ablation):
#     [pca_kr20]                    passage_retrieval_en = 87.5   (llama_main/passage.json)
#     [varrate_kr20]                passage_retrieval_en = 99.5   (llama_main/passage.json)
#     [varrate_random_waterfill_kr20] passage_retrieval_en = 93.0 (ablation/passage.json; seeded -> exact)
#     [varrate_mass_fixed_kr20]     gov_report           = 29.02  (ablation/fixed.json)
# Mismatch -> environment NOT canonical; fix before trusting the fisher/musique cells.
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
cp "$REPO/src/varrate_fisher_press.py" "$EVAL/varrate_fisher_press.py"     # fixed import name; identical bytes
                                                             # across jobs -> concurrent cp safe; NOT trap-removed
cd "$EVAL"
OUT=/path/to/team_workdir/kvpress_results/sigalloc_pex_llama
CFG="pca:0.20,varrate:0.20:random,varrate:0.20,varrate:0.20:fisher,varrate:0.20:mass:fixed"

echo "=== SMOKE (2%): fisher + fixed code paths before the full run ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en" RUN_CONFIGS="varrate:0.20:fisher,varrate:0.20:mass:fixed" \
  RUN_FRACTION=0.02 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/smoke" || { echo "SMOKE_FAILED"; exit 1; }
rm -rf "${OUT}/smoke"                                        # discard the 2% smoke output

echo "=== AWARE (paper regime; ACID -> pca/varrate/random passage 87.5/99.5/93.0, fixed gov 29.02) ==="
QUERY_AWARE=1 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/aware"

echo "=== AGNOSTIC (new arm: signal/alloc axes in the prefix-reuse regime) ==="
QUERY_AWARE=0 RUN_TASKS="passage_retrieval_en gov_report musique" RUN_CONFIGS="$CFG" \
  RUN_FRACTION=1.0 RUN_DUMP_PEX=1 python "$PEX" "${OUT}/agnostic"
echo "SIGALLOC_LL_CANONICAL_DONE"
