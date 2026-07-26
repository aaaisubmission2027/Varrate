# Final ablations — canonical results and logs

Every ablation behind the VarRate paper's review response, rerun in one canonical environment after
an earlier round was found to have drifted (`/path/to/team_workdir/user/...`, a different conda env,
uncalibrated bases). Canonical pins used throughout unless a directory's own README says otherwise:

- `HF_HOME=/path/to/team_workdir/hf_cache`, `LONGBENCH_REV=2e9ade51ebf45d98942056c0716234f9d5d257d5`
- canonical bases `pca_bases_{llama31,qwen}.pt` (never recalibrated mid-run)
- kvpress checkout pinned at `d689d7f`
- conda env `pytorch_fresh`

Each subdirectory holds `README.md` (claim, numbers, caveats), the result JSONs, and `logs/` (the raw
SLURM `.out`/`.err` for every job that produced or validated that ablation — smokes included, since a
passed smoke is part of the evidence a run is trustworthy). Rank/attention traces (tens of GB of
`.pt`) are excluded everywhere and noted as regenerable in the relevant README.

## Status

| # | Ablation | Directory | Verified | Outcome |
|---|---|---|---|---|
| 1 | KVzip re-gate | [`01_kvzip_regate/`](01_kvzip_regate/) | ✅ bootstrap | 3 ties + 1 significant loss (Qwen agnostic) — **report per-cell, not pooled** |
| 2 | Negative controls | [`02_negative_controls/`](02_negative_controls/) | ✅ bootstrap | VarRate beats both controls in all 12 pooled cells; magnitude spans +3.97 to +32.35 (model-dependent, ~8×) |
| 3+4 | Signal + allocation | [`03_04_signal_allocation/`](03_04_signal_allocation/) | ✅ bootstrap | Fisher ties mass (all 4 cells); allocation load-bearing (3 of 4 cells significant) |
| 5 | Floor r_min | [`05_floor_rmin/`](05_floor_rmin/) | ✅ bootstrap | Floor never *helps*; at KR15 removing it is significantly *better* (+0.24 pooled) |
| D1 | NIAH long-context (Llama) | [`D1_niah_longcontext_llama/`](D1_niah_longcontext_llama/) | ✅ reproduced | `tab:niah` matches exactly; 64K dip confirmed on a 3rd needle seed |
| D2 | Aggressive-budget KR8–12 | [`D2_aggsweep_budget/`](D2_aggsweep_budget/) | ✅ reproduced | All 4 acids exact; rerun matched a prior run **168/168 values, byte-for-byte** |
| D3 | Measured latency | [`D3_latency/`](D3_latency/) | ✅ complete | VarRate **+42.9%** on prefill-dominated retrieval, **−4.5% n.s.** on decode-dominated summarization — overhead is entirely front-loaded |
| D4 | Basis-rank cap R | [`D4_rankcap_basis/`](D4_rankcap_basis/) | ✅ acid 3/3 | R=1024 exactly reproduces canonical cells; R=2048 buys nothing over R=1024 |
| D5/F4 | RULER 32K–128K | [`D5_F4_ruler_longctx/`](D5_F4_ruler_longctx/) | ✅ 9/9 cells | All `oom=0`; ordering (VarRate > SnapKV) reverses at 128K, inside noise (n=40) |
| F1 | NIAH dip significance | [`F1_niah_dip_significance/`](F1_niah_dip_significance/) | ✅ n=225 | Both disputed cells now significant: dip −10.2pp / recovery +10.2pp, p_holm=1.7e-06, b/c 0/23 and 23/0 |
| F2 | Qwen cross-model | [`F2_qwen_crossmodel/`](F2_qwen_crossmodel/) | ✅ | +77.3pp (16K), b/c 58/0, p=6.9e-18 — replicates ~2× stronger than Llama |
| F3 | NIAH rank trace | [`F3_niah_ranktrace/`](F3_niah_ranktrace/) | ✅ reran twice, identical | Allocation **excluded** as the dip's mechanism (needle rank +44.3pp at 64K, n.s.) |
| F5 | Floor phase boundary | [`F5_floor_phase_boundary/`](F5_floor_phase_boundary/) | ✅ | κ\* = 7.42% derived from `waterfill`'s closed form, then verified: saturation between KR8/KR7 |

**All 14 complete and verified.** D3 was the last to land (job 20486457, COMPLETED 1:27:06 on
2026-07-25); its gov_report half had to be rerun after the combined job timed out, and the timeout
incidentally produced a warm-vs-cold control proving task-slicing does not perturb the wall-clock
measurement (max |Δ| 3.3% against a 20–35% per-example std).

## What "verified" means here

Every claim above was re-derived from the committed JSONs, not taken from an earlier summary. Four of
these ablations (3+4, 5, D2, D1) had never had their significance script actually run before a final
audit pass — only raw means had been read. Running them surfaced two real corrections (ablation 2's
per-model magnitude claim, and ablation 5's KR15 direction) alongside one exact reproduction
(aggsweep's 168 bootstrap values matched a prior run to the decimal) — see `02_negative_controls/` and
`05_floor_rmin/` for what changed and why.

## Cross-check that the canonical environment is deterministic

The Llama KR20 query-aware triple `{passage 99.5, gov_report 30.45, musique 31.97}` appears
bit-identical in four independently-run ablations: `02_negative_controls`, `03_04_signal_allocation`,
`05_floor_rmin`, and `D4_rankcap_basis` (its R=1024 arm, which is a mathematical no-op and therefore
*must* equal this cell). Four separate SLURM jobs, same numbers, every time.

## Regenerating

Each subdirectory's README has its own `Regenerating` section. The launcher scripts live in
`scripts/`; the analysis/significance scripts in `src/` and `scripts/significance_*.py`.
