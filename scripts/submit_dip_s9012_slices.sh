#!/bin/bash
# Split the last missing F1 cell (seed 9012, varrate) BY LENGTH so most of it clears the 1h
# interactive cap instead of waiting on fair-share.
#
# WHY: our fair-share is 0.057 (RawUsage 333M, EffectvUsage 1.0), so on gpuA100x4 our jobs price at
# priority ~710-776 against a 1293-job queue topped at 11291 -- effectively never. gpuA100x4-interactive
# carries PriorityJobFactor=10000 / PriorityTier=1000 against gpuA100x4's 100/100, and
# PriorityWeightPartition=11000, so the same job on the interactive partition is worth ~11000 extra
# priority points -- far more than the entire fair-share deficit. Anything that fits in 1h starts now.
#
# THE SLICES MERGE FOR FREE. analyze_niah_scaling.load_dir() globs pred_*.json and keys on
# (tag, length) parsed from the filename, so per-length slices writing into ONE output dir compose
# with no merge step. results.json is rewritten by each slice, but the analyzer reads only
# _meta.seed_env from it and every slice here carries seed=9012, so last-writer-wins is still correct.
#
# MEASURED, not guessed -- per-length wall clock from the sister slice (20478387, same config, same
# nvar, mtimes of its pred files):
#     start 06:23:33 -> 32K done 06:38:03 (load + 128K smoke + 32K sweep) -> 64K done 06:57:05
#     (+19:02) -> 128K done 07:53:55 (+56:50), total 01:30:27.
# So the 128K sweep ALONE is ~57 min; with model load and its own smoke it lands ~65 min and cannot
# fit the 1h cap. It stays on gpuA100x4 -- but as a 1-length job at 1:30 rather than a 3-length job
# at 4:00, which is a far better backfill candidate (SchedulerType=sched/backfill, 24 idle nodes).
set -euo pipefail
S=/path/to/team_workdir/KV_compression/scripts/run_niah_canonical.sh

# COMMA-SAFE: phase vars are set as REAL env vars, then --export=ALL. Never put a comma-containing
# value inside --export=...,VAR=val -- SLURM splits that list on commas (the bug that silently ran
# 1 of 3 configs in job 20453225). And never use the `VAR=x JID=$(sbatch ...)` prefix form: the
# assignment applies to the *assignment* statement, not to sbatch, so nothing is exported.
sub () {  # $1=jobname $2=lens $3=partition $4=walltime
  NIAH_PHASE_CONFIGS="varrate:0.20" NIAH_PHASE_OUT="dip_s9012_varrate" NIAH_PHASE_SEED=9012 \
  NIAH_PHASE_LENS="$2" NIAH_PHASE_NVAR=15 \
    sbatch --parsable --job-name="$1" --partition="$3" --time="$4" --export=ALL "$S"
}

echo "L=32768   (sweep ~6.5min measured) -> $(sub dip_s9012_v_L32  '32768'  gpuA100x4-interactive 01:00:00)"
echo "L=65536   (sweep ~19min measured)  -> $(sub dip_s9012_v_L64  '65536'  gpuA100x4-interactive 01:00:00)"
echo "L=131072  (sweep ~57min measured)  -> $(sub dip_s9012_v_L128 '131072' gpuA100x4            01:30:00)"
