#!/bin/bash
# Review follow-up F2: does the 64K dip / 128K recovery replicate on a SECOND model?
# App. app:niah's entire >16K result is Llama-only, while every other main result in the paper is
# reported on two models specifically to show the effect is not one architecture's quirk. This runs
# the SAME controlled NIAH protocol on Qwen2.5-7B (own canonical basis, 2-GPU shard, all 4 lengths,
# n=75/cell, dumps on), then the analyzer gives per-model paired dip/recovery tests plus a
# side-by-side length x model table.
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
# haystack, STRICT OOM, per-job runner copy). Qwen's full KV @128K is 7.5GB vs Llama's 17.2GB
# (28 layers x 4 kv-heads vs 32 x 8), so the 2-GPU shard that already fits Llama fits Qwen easily --
# the worker still runs its STRICT 128K smoke first, which fails fast if that ever stops holding.
# One job per config = 3 short shared jobs so they backfill.
#
# COMMA-SAFE: phase vars set as REAL env vars, then --export=ALL (SLURM splits --export lists on commas).
# Usage: bash scripts/submit_niah_qwen.sh
set -e
cd "$(dirname "$0")/.."
S=scripts/run_niah_canonical.sh
sub () {  # $1=jobname $2=config $3=outsub
  NIAH_PHASE_MODEL=qwen NIAH_PHASE_CONFIGS="$2" NIAH_PHASE_OUT="$3" NIAH_PHASE_SEED=1234 \
  NIAH_PHASE_LENS="16384 32768 65536 131072" NIAH_PHASE_NVAR=15 \
    sbatch --parsable --job-name="$1" --time=05:00:00 --export=ALL "$S"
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
