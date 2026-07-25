# Basis-rank cap R (branch ablation 4) — query-AWARE, canonical rerun

Llama-3.1-8B-Instruct, KR20, `mass:waterfill`, **`QUERY_AWARE=1`** (the published regime,
TechnicalAppendix.tex:1111), `RUN_FRACTION=1.0` (n=200/task), canonical basis
`pca_bases_llama31.pt` for R≤1024 and the extended `pca_bases_llama31_r2048.pt` for R=2048.
Jobs 20479262 (passage arms) + 20484849/50/51/52/53/54 (the rest, as sub-1h interactive slices).

## Acid test: all three values reproduce exactly

R=1024 is a *mathematical no-op* — the basis has 1024 columns, so capping at 1024 removes nothing.
It therefore must return the canonical KR20 cells. Pre-registered target **99.5 / 30.45 / 31.97**:

| R | passage_retrieval_en | gov_report | musique |
|---|---|---|---|
| 256 | 89.5 | 29.58 | 30.16 |
| 512 | 99.0 | 30.85 | 31.74 |
| **1024** | **99.5** ✓ | **30.45** ✓ | **31.97** ✓ |
| 2048 | 99.5 | 29.87 | 30.5 |

Musique at **31.97, not 31.76**, also confirms the *canonical* basis rather than the appendix one —
the runner flags 30.04/31.76 as the wrong-basis signature.

## Finding: rank 1024 is sufficient; R=2048 buys nothing

R=2048 ties R=1024 on passage (99.5) and is *worse* on gov_report (29.87 vs 30.45) and musique
(30.5 vs 31.97). Extending the basis past the codec's own rank does not help and may cost slightly.
Going the other way, R=256 is where it breaks: −10.0 on passage, −1.8 on musique, −0.9 on gov_report.

## An earlier run of this ablation was in the WRONG REGIME

The first canonical attempt (job 20461318) ran `QUERY_AWARE=0`. The paper states this ablation in the
query-aware regime, so that arm answers a different question and is **not** what this directory
holds. It is kept separately under `results/rankcap_canonical/` as the agnostic comparison; every
number here is `query_aware=True`, verified per-cell in the `pex_*.json` dumps.

## Why slicing across jobs is safe here — verified, not assumed

The sweep was split by (task, R) across six SLURM jobs to fit the 1h interactive cap. That is only
legitimate if each cell is independent of what ran beside it. From `router_run_pex.py:117-142`:
each task loads its own parquet and does `df = df0.copy()` per config; `make_press(spec)` is rebuilt
per (task, config); and at `RUN_FRACTION=1.0` the `random_state=42` subsample never executes, so
there is no RNG at all.

The empirical check is stronger than the argument. Every `pex_*.json` stores `fp`, an md5 of the
example answers in order. Across all four R arms of each task — computed in **four different jobs** —
there is exactly one fingerprint per task:

| task | distinct (fp, query_aware, n) across all arms |
|---|---|
| gov_report | 1 → `(c59c4ed57243, True, 200)` |
| musique | 1 → `(d14c547a7276, True, 200)` |
| passage_retrieval_en | 1 → `(44f467cbfccc, True, 200)` |

Identical example set, identical order, identical regime, in every job.

`results_merged.json` was assembled by `src/merge_slice_results.py`, which treats a cell computed
twice with *different* values as FATAL rather than last-writer-wins. It merged 7 dirs with zero
conflicts.

## Files

`results_merged.json` (all 12 cells) and the 12 `pex_*.json` per-example vectors, which are what the
paired-over-examples bootstrap consumes.

## Logs

SLURM job → what it did:

- `20458585 rankcap_smoke`
- `20479262 rankcap_ll_canon(aware, cancelled after banking 3 cells)`
- `20484849-54 rc_s_*(6 slices completing it)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
