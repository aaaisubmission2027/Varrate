#!/bin/bash
# Review follow-up F3: mechanistic trace of the 64K dip -- does VarRate's rank allocation to the
# NEEDLE's own tokens change at 64K relative to 32K/128K?
#
# One job, not slices: it is a single config (rank traces are only meaningful for VarRate) and the
# analyzer reads all lengths from ONE results dir, so splitting lengths into separate jobs would
# either collide on results.json or scatter the rank logs. ~40-50min of work at n=40 x 3 lengths plus
# trace I/O; 3h wall for margin.
#
# Trace size (measured from the schema): rvec+sal fp32 + coded bool = 9 bytes/token per
# (layer, example) -> 32K 0.38GB + 64K 0.75GB + 128K 1.51GB ~= 2.6GB total at stride 1. Set
# NIAH_PHASE_RANK_STRIDE=2 to halve it (16 of 32 layers) if disk is tight.
#
# n=40/length (NVAR=8 x 5 depths) matches the ablation branch's F3 rather than the controlled protocol's
# n=75, because this is a mechanism probe, not an accuracy measurement -- the accuracy cells come from
# the main NIAH slices.
# Usage: bash scripts/submit_niah_ranktrace.sh
set -e
cd "$(dirname "$0")/.."
# The env prefix must attach to the sbatch command ITSELF, not to an assignment whose right-hand side
# is a command substitution: `VAR=x JID=$(sbatch ...)` does NOT put VAR in sbatch's environment (the
# substitution is expanded before the prefix takes effect), so --export=ALL then exports a shell that
# never had the phase vars and the worker silently falls back to its DEFAULTS. That is exactly what
# happened to job 20462468: it ran the default 4-config x 4-length sweep under seed 1234 instead of the
# seed-777 slice it was meant to be, and burned 3h into a TIMEOUT. Verified: `FOO=bar OUT=$(env|grep -c
# ^FOO=)` gives 0, while `FOO=bar env|grep -c ^FOO=` gives 1.
JID=$(NIAH_PHASE_MODEL=llama NIAH_PHASE_CONFIGS="varrate:0.20" NIAH_PHASE_OUT="ranktrace" \
      NIAH_PHASE_SEED=1234 NIAH_PHASE_LENS="32768 65536 131072" NIAH_PHASE_NVAR=8 \
      NIAH_PHASE_LOGRANKS=1 NIAH_PHASE_RANK_STRIDE="${NIAH_PHASE_RANK_STRIDE:-1}" \
      sbatch --parsable --job-name=niah_ranktrace --time=03:00:00 --export=ALL \
             scripts/run_niah_canonical.sh)
echo "niah_ranktrace -> $JID"
echo
echo "When it finishes, analyze the needle-rank profile:"
echo "  python src/analyze_niah_rank_trace.py /path/to/team_workdir/kvpress_results/niah_canonical/ranktrace \\"
echo "    --tag varrate_kr20 --lens 32768 65536 131072 \\"
echo "    --out /path/to/team_workdir/kvpress_results/niah_canonical/ranktrace/trace_analysis.json"
