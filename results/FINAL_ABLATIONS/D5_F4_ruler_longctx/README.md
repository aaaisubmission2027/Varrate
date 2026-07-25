# RULER 32K–128K long-context cross-check (branch ablation 5 / review follow-up F4)

Llama-3.1-8B-Instruct, KR20, query-agnostic, canonical basis, RULER's own generated data at
`/path/to/team_workdir/ruler_local/data/<len>/`, n=10 **per task** across 4 tasks (`niah_single_1`,
`niah_multikey_1`, `niah_multivalue`, `qa_1`) = n=40/cell, seed 42, 2-GPU shard (`NIAH_MAXMEM=10,10`).
Jobs 20478942 (32K + 64K-full) + 20484845/46/47/48 (the rest, as sub-1h interactive slices).

## All 9 cells

| ctx | full | snapkv_kr20 | **varrate_kr20** |
|---|---|---|---|
| 32768 | 95.0 | 93.12 | **94.38** |
| 65536 | 91.88 | 90.62 | **91.88** |
| 131072 | 90.0 | 90.0 | **88.75** |

Every cell ran with **`oom=0`**, including all of 128K. RULER at 128K on the 2-GPU shard had never
been executed before this run — it was the one genuinely untested path, and it fits.

## ⚠️ The ordering does not survive to 128K

VarRate leads SnapKV by +1.26 at 32K and again at 64K, and matches uncompressed exactly at 64K
(91.88 vs 91.88). At 128K it lands **below** SnapKV (88.75 vs 90.0).

With n=40 and a ±8.48 CI that gap is far inside noise, so this is **not** evidence of a real deficit
at 128K — but it does mean the claim "VarRate > SnapKV on RULER" **cannot be stated unqualified**.
The defensible reading is: VarRate ahead at 32K/64K, a tie at 128K. Anyone wanting a directional
claim at 128K needs more than n=40.

## Why slicing across jobs is safe here — verified, not assumed

The sweep was split by context length (and at 128K by config) across five SLURM jobs to fit the 1h
interactive cap. `load_local_ruler()` (`router_run_longctx_local.py:58`) samples with
`pd.Series(recs).sample(n=n_per_task, random_state=seed)` — an **explicit per-call seed**, not a
global RNG that advances — so a length's draw cannot depend on what ran before it.

Confirmed empirically before the slices were submitted: probe job 20483595 ran 32K **alone** and
canonical job 20478942 ran 32K as the **first of three**, and the two agree to the decimal
(95.0 / 93.12 / 94.38). A length-only slice reproduces the sequenced run.

`results_merged.json` was assembled by `src/merge_slice_results.py`, which treats a cell computed
twice with *different* values as FATAL rather than last-writer-wins. It merged 5 dirs with zero
conflicts.

Note on layout: `pred_*.json` are named per (config, ctxlen) and never collide, but `results.json` is
rebuilt from scratch by each process and holds only that process's cells — hence per-slice dirs plus
an explicit merge. `results_firstslice.json` is the original job's partial aggregate, kept for audit.

## Files

`results_merged.json` (all 9 cells, with per-task breakdowns and `n_oom` per cell) and the 9
`pred_*.json` prediction dumps.

## Logs

SLURM job → what it did:

- `20461224 ruler_smoke`
- `20461319 ruler_ll_canon(original single-length 16K, superseded)`
- `20483595 probe_ruler`
- `20478942 ruler_local_canon(cancelled after banking 4 cells)`
- `20484845-48 ruler_s_*(4 slices completing it)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
