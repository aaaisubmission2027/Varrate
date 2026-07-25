# NIAH rank trace (review follow-up F3) — the 64K dip is NOT an allocation failure

Canonical env, Llama-3.1-8B-Instruct, `varrate:0.20`, query-agnostic, pinned haystack `43e65341`,
seed 1234, n=30 needles/cell at L ∈ {32K, 64K, 128K}, rank logging on at layer stride 1
(job 20481545, 43:16 on the 1h interactive partition; analysis job 20483201).

## The question

F1 established the dip is real and compression-specific (64K −11.3pp, p_holm=6.1e-05, while the
uncompressed model is flat). It did not say *where* it comes from. The obvious first suspect is
allocation: if water-filling simply gives the needle less rank at 64K, the mechanism is settled.
This measures exactly that.

## Answer: no. The needle gets the same rank at the dip length.

Paired by `(example, depth)` — the needle set is identical at every length, so this is a paired
comparison of *the same needle's own allocated rank* across lengths:

| needle rank | Δ | 95% CI | n | |
|---|---|---|---|---|
| L=65536 vs L=32768 | **+44.3** | [−23.0, +113.4] | 30 pairs | n.s. |
| L=131072 vs L=32768 | **+48.0** | [−46.0, +144.8] | 30 pairs | n.s. |

If anything the needle gets *more* rank at 64K, not less. Within each length, the needle is also
indistinguishable from the rest of the context:

| L | needle | rest | Δ | 95% CI |
|---|---|---|---|---|
| 32768 | 260.4 | 297.0 | −36.6 | [−74.8, +3.0] |
| 65536 | 304.6 | 298.5 | +6.1 | [−75.8, +92.1] |
| 131072 | 308.4 | 299.4 | +9.0 | [−85.7, +106.5] |

**So allocation is excluded as the mechanism.** The dip lives downstream — in what the retained
subspace preserves, or in decoding — not in how much rank the needle is given. That is a sharper
statement than the paper's current fully-open "mechanism not established", and it is a *negative*
result reported as one.

### What this does NOT claim

n=30 needles, so the CIs are wide. The 64K interval's lower bound is −23 against a mean rank of
~300, which bounds any needle-rank deficit at **< 8%**. Read it as "no allocation deficit larger
than 8%", not as "proven equal". A tighter bound needs more needles, not a different analysis.

## Instrument note (why the first attempt saw nothing)

The decile-mean profile cannot resolve a 12-token needle inside a 64K context — it is averaged away
by ~5000 tokens of neighbours in its own decile. The needle had to be located explicitly, which is
why `niah_run.py` records `needle_frac` (the needle's character span as a fraction of the context)
alongside every rank vector, and this analyzer compares the needle's own window against the rest.

## Two by-products worth keeping

**The pooled-correlation artifact, quantified.** App. `app:floor` warns that pooling `corr(rank,
salience)` across passes inflates it. Measured here: within-pass **0.043–0.053**, pooled
**0.087–0.103** — pooling roughly *doubles* the correlation. The appendix's caution now has a number.

**Attention-sink onset.** Decile mean rank is U-shaped, dominated by recency (last decile 752–952 at
32K). At 128K *only*, the first decile also spikes (566 vs 118 at 32K) — the sink appears at the
longest length and not below it.

## Files

`ranktrace_analysis.json` carries `paired_cross_length` and `needle_vs_rest_stats` (the headline
numbers) plus `agg` (deciles, correlations, floor occupancy) and the raw per-needle pairs.
The rank traces themselves (1.9 GB of `.pt`) stay on scratch; regenerate with
`bash scripts/submit_niah_ranktrace.sh`. The bootstrap is seeded (`boot_ci(seed=0)`), so re-running
the analyzer reproduces the CIs exactly — verified across jobs 20483001 and 20483201.

## Logs

SLURM job → what it did:

- `20478604 ranktrace_smoke`
- `20481545 niah_ranktrace`
- `20483001+20483201 f3_analyze(run twice -- identical, confirms persistence patch changed no computation)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
