#!/bin/bash
# Launch the canonical NIAH sweep as 5 parallel 2-GPU slices (instead of one 36h monolith).
# Slices build bit-identical inputs (seed+revision pinned), write separate dirs, merge exactly by tag.
#   4 x MAIN slices (seed 1234, n=75/cell, all 4 lengths): full / snapkv / kivi / varrate   ~5-6h each
#   1 x SEED2 slice (seed 777, n=30/cell, 64K+128K, 3 configs): needle-set variability      ~3h
# Usage: bash scripts/submit_niah_parallel.sh
set -e
cd "$(dirname "$0")/.."
S=scripts/run_niah_llama_canonical.sh
sub () {  # $1=job-name  $2=time  $3=CONFIGS  $4=OUT  [$5=SEED  $6=LENS  $7=NVAR]
  # Set the phase vars as REAL env vars, then --export=ALL propagates them. Do NOT list them inside
  # --export=... : SLURM splits that list on commas, so a comma-containing value like
  # 'full,snapkv:0.20,varrate:0.20' was truncated to 'full' (only the seed2 slice ran, and it silently
  # ran 1 of 3 configs). --export=ALL carries the exported env verbatim -- commas in values are safe.
  NIAH_PHASE_CONFIGS="$3" NIAH_PHASE_OUT="$4" NIAH_PHASE_SEED="${5:-1234}" \
  NIAH_PHASE_LENS="${6:-16384 32768 65536 131072}" NIAH_PHASE_NVAR="${7:-15}" \
    sbatch --parsable --job-name="$1" --time="$2" --export=ALL "$S"
}
echo "main_full    -> $(sub niah_full    10:00:00 'full'         main_full)"
echo "main_snapkv  -> $(sub niah_snapkv  10:00:00 'snapkv:0.20'  main_snapkv)"
echo "main_kivi    -> $(sub niah_kivi    10:00:00 'kivi:2'       main_kivi)"
echo "main_varrate -> $(sub niah_varrate 10:00:00 'varrate:0.20' main_varrate)"
echo "seed2        -> $(sub niah_seed2   06:00:00 'full,snapkv:0.20,varrate:0.20' seed2 777 '65536 131072' 6)"
squeue -u $USER -o "%.12i %.14j %.2t %.8M %R"
