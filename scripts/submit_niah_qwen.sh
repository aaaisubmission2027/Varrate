#!/bin/bash
# Review follow-up F2: does the 64K dip / 128K recovery replicate on a SECOND model?
# App. app:niah's entire >16K result is Llama-only, while every other main result in the paper is
# reported on two models specifically to show the effect is not one architecture's quirk. This runs
# the SAME controlled NIAH protocol on Qwen2.5-7B (own canonical basis, 2-GPU shard, n=75/cell,
# dumps on) over Qwen's NATIVE length range (16K/32K -- see the blocker note below), then the
# analyzer gives per-model paired dip/recovery tests plus a side-by-side length x model table.
#
# SEED = 1234, THE SAME AS LLAMA (deviates from the ablation branch's run_niah_qwen_controlled.sh, which
# used 4321). The question here is "is the dip model-specific?", so the clean design changes exactly
# ONE variable: the model. Using a different needle draw as well would confound the two -- and the
# needle draw demonstrably matters (Llama SnapKV@64K reads 48.0 / 61.3 / 66.7 across three draws), so
# a flat Qwen curve at a different seed could not be attributed to the model. The haystack text still
# differs between models because each tokenizer truncates to its own L tokens; holding the needle
# VALUES fixed is the part we can control.
#
# Reuses the parametric worker run_niah_canonical.sh via NIAH_PHASE_MODEL=qwen (canonical env, pinned
# haystack, STRICT OOM, per-job runner copy). The worker smokes at the LARGEST length the slice
# actually runs (32K here, not a pointless 128K prefill), and memory was never the constraint anyway:
# Qwen's full KV @128K is 7.5GB vs Llama's 17.2GB (28 layers x 4 kv-heads vs 32 x 8).
# SLICED BY CONFIG, NOT BY LENGTH: 3 short shared jobs that backfill, while keeping BOTH lengths in
# each run dir -- the analyzer pairs lengths WITHIN a dir (that pairing is what makes the McNemar
# test valid), so splitting 16K and 32K into separate jobs would silently destroy the paired analysis.
#
# COMMA-SAFE: phase vars set as REAL env vars, then --export=ALL (SLURM splits --export lists on commas).
# Usage: bash scripts/submit_niah_qwen.sh
#
# *** BLOCKER FOUND BY THE SMOKE (job 20478366) -- READ BEFORE ENABLING >32K ***
# Qwen2.5-7B-Instruct has max_position_embeddings=32768 and rope_scaling=None: it natively supports
# only 32K. Llama-3.1-8B has 131072 with YaRN-style scaling (factor 8), which is why the Llama sweep
# to 128K is valid. Measured in the smoke, UNCOMPRESSED Qwen:
#     full @ 16K = 100.0    full @ 32K = 100.0    full @ 128K = 0.0
# At 128K the uncompressed model itself scores zero, so there is no headroom in which a
# compression-induced dip could even be observed -- every method would read ~0 and the comparison
# would be meaningless. the ablation branch's smoke (job 20441435) only checked MEMORY (does the 2-GPU
# shard avoid OOM) and concluded "confirmed non-issue"; it never checked whether the model still
# WORKS at that length, which is the actual blocker.
# Options, in order of honesty:
#   1. QWEN_LENS_MODE=native (default here): run 16K/32K only -- inside Qwen's real range. This
#      cannot answer "does the 64K dip replicate", but it does test whether Qwen shows the same
#      ONSET of compression degradation (the smoke already hints it does: at 32K, n=3,
#      full=100 / varrate=66.7 / snapkv=33.3).
#   2. Enable YaRN on Qwen (rope_scaling factor 4 -> 128K, Qwen's own documented recipe) and rerun.
#      That is a MODEL-CONFIG change, so it must be stated in the paper as such; it is a scientific
#      decision, not a script flag, and niah_run.py would need the rope_scaling override.
#   3. Report app:niah as Llama-only and say so explicitly, which is what the paper does today.
# QWEN_LENS_MODE=force overrides this guard if you really want the >32K cells anyway.
set -e
cd "$(dirname "$0")/.."
S=scripts/run_niah_canonical.sh
case "${QWEN_LENS_MODE:-native}" in
  native) LENS="16384 32768" ;;
  force)  LENS="16384 32768 65536 131072"
          echo "WARNING: QWEN_LENS_MODE=force -- running Qwen beyond its native 32K; uncompressed" >&2
          echo "         accuracy at those lengths is ~0, so the cells are not interpretable." >&2 ;;
  *) echo "QWEN_LENS_MODE must be native|force (see the blocker note above), got ${QWEN_LENS_MODE}"; exit 1 ;;
esac
echo "Qwen NIAH lengths: $LENS   (QWEN_LENS_MODE=${QWEN_LENS_MODE:-native})"
sub () {  # $1=jobname $2=config $3=outsub
  NIAH_PHASE_MODEL=qwen NIAH_PHASE_CONFIGS="$2" NIAH_PHASE_OUT="$3" NIAH_PHASE_SEED=1234 \
  NIAH_PHASE_LENS="$LENS" NIAH_PHASE_NVAR=15 \
    sbatch --parsable --job-name="$1" --time=02:00:00 --export=ALL "$S"   # 16K+32K only -> ~40min; short walls backfill
}
echo "qwen_full    -> $(sub niah_qw_full    'full'         main_full)"
echo "qwen_snapkv  -> $(sub niah_qw_snapkv  'snapkv:0.20'  main_snapkv)"
echo "qwen_varrate -> $(sub niah_qw_varrate 'varrate:0.20' main_varrate)"
echo
echo "When all 3 finish, run the cross-model comparison:"
echo "  R=/path/to/team_workdir/kvpress_results"
echo "  python src/analyze_niah_scaling.py --out \$R/niah_crossmodel.json \\"
echo "    --group llama=\$R/niah_canonical/main_full,\$R/niah_canonical/main_snapkv,\$R/niah_canonical/main_varrate \\"
echo "    --group qwen=\$R/niah_canonical_qwen/main_full,\$R/niah_canonical_qwen/main_snapkv,\$R/niah_canonical_qwen/main_varrate"
squeue -u $USER -o "%.12i %.16j %.2t %.8M %R" | head -8
