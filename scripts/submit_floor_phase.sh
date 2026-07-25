#!/bin/bash
# Review follow-up F5: where does the r_min floor actually start binding?
#
# DESIGNED AROUND A CLOSED-FORM PREDICTION, not a blind scan. waterfill() saturates every coded token
# at the floor exactly when B <= n_coded * r_min, and with the real constants (D=2048, r_min=16,
# stride=16, recent=64) that solves to
#     kappa* = (n_coded * r_min / D + n_ref)/L  ->  7.7% at L=8K, 7.4% at 13K, ~7.0% as L->inf.
# Everything already measured agrees: the canonical floor run reads 0.007-0.011% occupancy at
# KR20/15/10 (slack) and a KR5 smoke read 100% (saturated). So the boundary is bracketed in (5%,10%).
#
# the ablation branch's run_floor_phase_llama.sh sweeps KR 0.08/0.05/0.03/0.02/0.01, which straddles the
# boundary once and then spends three full runs at 0.03/0.02/0.01 -- all far below 7%, all guaranteed
# to read 100%, none informative. This sweeps 8/7.5/7/6.5/6 instead, straight through the predicted
# transition, so the run TESTS the derivation rather than rediscovering that 1% is small.
#
# Cost: floor occupancy is a property of the allocation and converges in a handful of forward passes,
# so this uses RUN_FRACTION=0.1 (n~20/task) rather than the full 200. His version runs 3 tasks x 200
# examples x 2 arms x 5 budgets (~6k generations, ~14GB of traces) to answer a question that needs a
# fraction of it -- and at KR<=8% the accuracy numbers themselves are not usable anyway.
#
# Reuses run_floor_llama_canonical.sh, already GPU-proven (job 20441586) with the canonical trace
# press -- that script drives router_run.py with RUN_LOG_RANKS=1, which passes log_ranks= to the
# sha-pinned VarRatePress and raises TypeError on canonical (same blocker as F3-1).
# Usage: bash scripts/submit_floor_phase.sh
set -e
cd "$(dirname "$0")/.."
S=scripts/run_floor_phase_worker.sh
# INTEGER percents only. The press tags with int(kr*100), so fractional budgets collide:
# 0.075 and 0.07 both tag varrate_kr7, and 0.065/0.06 both tag varrate_kr6 -- two budgets would be
# indistinguishable by tag, and the analyzer's round() would disagree with the runner's int()
# (7.5 -> 8 vs 7). Predicted kappa* is 7.3-7.5% at real LongBench lengths, so 9/8 should read slack
# and 7/6/5 binding: the transition is bracketed between KR8 and KR7 with integer budgets alone.
for KR in 0.09 0.08 0.07 0.06 0.05; do
  TAG=kr$(python3 -c "print(int(${KR}*100))")                  # matches the press tag exactly
  echo "$TAG -> $(FLOOR_KR=$KR FLOOR_SUB=$TAG sbatch --parsable --job-name=floorphase_$TAG \
        --time=02:00:00 --export=ALL "$S")"
done
echo
echo "When all 5 finish, test the closed-form prediction:"
echo "  R=/path/to/team_workdir/kvpress_results/floor_phase"
echo "  python src/analyze_floor_phase.py --rmin 16 --out \$R/floor_phase_analysis.json \\"
echo "    --point 0.09=\$R/kr9 --point 0.08=\$R/kr8 --point 0.07=\$R/kr7 \\"
echo "    --point 0.06=\$R/kr6 --point 0.05=\$R/kr5"
squeue -u $USER -o "%.12i %.16j %.2t %.8M %R" | head -8
