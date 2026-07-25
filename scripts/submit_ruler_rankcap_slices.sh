#!/bin/bash
# Finish the RULER cross-check (D5/F4) and the basis-rank-cap ablation (D4, query-AWARE) as sub-1h
# interactive slices, after jobs 20478942 / 20479262 banked what fit in one hour and were cancelled.
#
# ALREADY BANKED -- these cells are NOT recomputed:
#   ruler   ruler_local_canonical/      32K x {full, snapkv, varrate}, 64K x full
#   rankcap rankcap_pex_llama_aware/main/  passage x {R256=89.5, R512=99.0, R1024=99.5}
#                                          (R1024=99.5 is the ACID value -- R=1024 is a no-op, so it
#                                          must reproduce the canonical KR20 cell, and it does)
#
# Sizing is measured, not guessed:
#   ruler   2:48/config @32K (job 20478942 mtimes) -> x2.9 @64K = 8.1 min, x8.8 @128K = 24.6 min
#   rankcap per-arm aware vs agnostic is only 1.02-1.05x (R512 5:50 vs 5:33, R1024 6:01 vs 5:53);
#           the apparent "1.31x" earlier was startup (basis verify + 3 smokes), not per-arm cost.
#           So gov_report ~41-43 min/arm -> one arm per job; passage ~6 min, musique ~7.5 min.
set -euo pipefail
R=/path/to/team_workdir/KV_compression/scripts/run_ruler_slice.sh
K=/path/to/team_workdir/KV_compression/scripts/run_rankcap_slice.sh

# COMMA-SAFE + no `VAR=x JID=$(sbatch)` prefix form (that assigns to the assignment statement, not to
# sbatch, so nothing is exported -- the bug that made job 20462468 run defaults for 3h).
rs () {  # $1=jobname $2=ctxlens $3=configs $4=outsubdir
  RULER_SLICE_CTXLENS="$2" RULER_SLICE_CONFIGS="$3" RULER_SLICE_OUT="$4" \
    sbatch --parsable --job-name="$1" --export=ALL "$R"
}
ks () {  # $1=jobname $2=tasks $3=configs $4=basis $5=outsubdir
  RC_TASKS="$2" RC_CONFIGS="$3" RC_BASIS="$4" RC_OUT="$5" \
    sbatch --parsable --job-name="$1" --export=ALL "$K"
}

V=varrate:0.20:mass:waterfill
echo "── RULER (5 cells left) ──"
echo "  64K snapkv+varrate (~20 min) -> $(rs ruler_s_64rest  '65536'  'snapkv:0.20,varrate:0.20' s_64rest)"
echo "  128K full          (~29 min) -> $(rs ruler_s_128full '131072' 'full'                     s_128full)"
echo "  128K snapkv        (~29 min) -> $(rs ruler_s_128snap '131072' 'snapkv:0.20'              s_128snap)"
echo "  128K varrate       (~29 min) -> $(rs ruler_s_128var  '131072' 'varrate:0.20'             s_128var)"

echo "── RANK-CAP, query-aware (9 cells left) ──"
echo "  musique R256/512/1024 (~25 min) -> $(ks rc_s_musq  'musique'                "$V:R256,$V:R512,$V:R1024" orig s_musq)"
echo "  gov_report R256       (~46 min) -> $(ks rc_s_gov256 'gov_report'            "$V:R256"                  orig s_gov256)"
echo "  gov_report R512       (~46 min) -> $(ks rc_s_gov512 'gov_report'            "$V:R512"                  orig s_gov512)"
echo "  gov_report R1024      (~46 min) -> $(ks rc_s_gov1k  'gov_report'            "$V:R1024"                 orig s_gov1k)"
echo "  R2048 passage+musique (~20 min) -> $(ks rc_s_2048sh 'passage_retrieval_en musique' "$V:R2048"          ext  s_2048sh)"
echo "  R2048 gov_report      (~46 min) -> $(ks rc_s_2048gv 'gov_report'            "$V:R2048"                 ext  s_2048gv)"

cat <<'EOF'

When they land, reassemble the aggregates (per-cell pred_*/pex_* files never collide; only
results.json needs merging, and the merger treats a disagreeing duplicate cell as FATAL):
  B=/path/to/team_workdir/kvpress_results
  python src/merge_slice_results.py $B/ruler_local_canonical/results_merged.json \
      $B/ruler_local_canonical $B/ruler_local_canonical/s_*
  python src/merge_slice_results.py $B/rankcap_pex_llama_aware/results_merged.json \
      $B/rankcap_pex_llama_aware/main $B/rankcap_pex_llama_aware/s_*
EOF
