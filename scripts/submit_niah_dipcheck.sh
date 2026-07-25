#!/bin/bash
# Review follow-up F1: is the 64K dip / 128K recovery real, or needle-draw luck?
# Adds TWO independent canonical needle seeds (5678, 9012) at the three lengths the dip/recovery
# claims involve (32K/64K/128K), then pools with the existing canonical seed-1234 run (n=75/cell,
# already complete: niah_canonical/main_{full,snapkv,varrate}) -> n=225 paired examples per cell.
#
# Reuses the EXISTING parametric worker run_niah_llama_canonical.sh (already GPU-proven by 5 completed
# slices) rather than adding a new one -- so this kit is a submit script + the analyzer, no new runner.
# One job per (seed, config) = 6 short shared jobs (~1.5h each) so they backfill, the lesson from the
# aggsweep monoliths. 16K is deliberately skipped for the extra seeds: it is saturated at 100% for
# every config, so it carries no information about the dip (the 65536:16384 pair still gets tested,
# from seed 1234, and the analyzer reports its seed coverage honestly).
#
# COMMA-SAFE: phase vars are set as REAL env vars, then --export=ALL. Never put a comma-containing
# value inside --export=...,VAR=val -- SLURM splits that list on commas (the bug that silently
# truncated niah_seed2's config list to 'full'; see commit f0d5df9).
# Usage: bash scripts/submit_niah_dipcheck.sh
set -e
cd "$(dirname "$0")/.."
S=scripts/run_niah_llama_canonical.sh
LENS="32768 65536 131072"
sub () {  # $1=jobname $2=seed $3=config $4=outsub
  NIAH_PHASE_CONFIGS="$3" NIAH_PHASE_OUT="$4" NIAH_PHASE_SEED="$2" \
  NIAH_PHASE_LENS="$LENS" NIAH_PHASE_NVAR=15 \
    sbatch --parsable --job-name="$1" --time=04:00:00 --export=ALL "$S"
}
for SEED in 5678 9012; do
  echo "s${SEED}_full    -> $(sub dip_s${SEED}_full    $SEED 'full'         dip_s${SEED}_full)"
  echo "s${SEED}_snapkv  -> $(sub dip_s${SEED}_snapkv  $SEED 'snapkv:0.20'  dip_s${SEED}_snapkv)"
  echo "s${SEED}_varrate -> $(sub dip_s${SEED}_varrate $SEED 'varrate:0.20' dip_s${SEED}_varrate)"
done
echo
echo "When all 6 finish, pool all three seeds and run the paired significance test:"
echo "  R=/path/to/team_workdir/kvpress_results/niah_canonical"
echo "  python src/analyze_niah_scaling.py --out \$R/dipcheck_analysis.json --group llama=\\"
echo "    \$R/main_full,\$R/main_snapkv,\$R/main_varrate,\\"
echo "    \$R/dip_s5678_full,\$R/dip_s5678_snapkv,\$R/dip_s5678_varrate,\\"
echo "    \$R/dip_s9012_full,\$R/dip_s9012_snapkv,\$R/dip_s9012_varrate"
squeue -u $USER -o "%.12i %.16j %.2t %.8M %R" | head -12
