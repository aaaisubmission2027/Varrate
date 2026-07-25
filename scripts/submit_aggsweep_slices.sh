#!/bin/bash
# Launch the canonical aggressive-budget sweep as 6 short KR-slices (3 KR x 2 models) instead of two
# 15h monoliths -- so they backfill into small gaps. Slices pool exactly (pinned snapshot + canonical
# basis; per-(tag,task) pex files never collide across KR). kivi:2 (KR-independent reference) rides the
# KR8 slice of each model so it still runs once per model.
#
# COMMA-SAFE: the phase vars are set as REAL env vars, then --export=ALL propagates them. Do NOT put a
# comma-containing value inside --export=...,VAR=val -- SLURM splits that list on commas (the bug that
# truncated niah_seed2's config list to 'full'). --export=ALL carries the exported env verbatim.
# Usage: bash scripts/submit_aggsweep_slices.sh
set -e
cd "$(dirname "$0")/.."
S=scripts/run_aggsweep_slice_canonical.sh
sub () {  # $1=jobname $2=model $3=sub $4=CFG
  AGGSW_MODEL="$2" AGGSW_SUB="$3" AGGSW_CFG="$4" \
    sbatch --parsable --job-name="$1" --time=06:00:00 --export=ALL "$S"
}
echo "ll_kr8   -> $(sub aggsw_ll_kr8  llama kr8  'snapkv:0.08,varrate:0.08,pca:0.08,kivi:2')"
echo "ll_kr10  -> $(sub aggsw_ll_kr10 llama kr10 'snapkv:0.10,varrate:0.10,pca:0.10')"
echo "ll_kr12  -> $(sub aggsw_ll_kr12 llama kr12 'snapkv:0.12,varrate:0.12,pca:0.12')"
echo "qw_kr8   -> $(sub aggsw_qw_kr8  qwen  kr8  'snapkv:0.08,varrate:0.08,pca:0.08,kivi:2')"
echo "qw_kr10  -> $(sub aggsw_qw_kr10 qwen  kr10 'snapkv:0.10,varrate:0.10,pca:0.10')"
echo "qw_kr12  -> $(sub aggsw_qw_kr12 qwen  kr12 'snapkv:0.12,varrate:0.12,pca:0.12')"
squeue -u $USER -o "%.12i %.14j %.2t %.8M %.10l %R"
