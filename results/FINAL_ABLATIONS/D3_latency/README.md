# Measured latency (branch ablation 3) — PARTIAL, passage complete / gov_report incomplete

Llama-3.1-8B-Instruct, KR20, `--exclusive` (wall-clock is the measurand, so a co-tenant is a
confound), n=18 measured, WARMUP=4, 3 repeats with alternating config order. Job 20478076.

## ⚠️ This directory is INCOMPLETE

Job 20478076 **TIMED OUT** at 1:00:27 during gov_report repeat 2.

| task | repeats banked |
|---|---|
| passage_retrieval_en | rep0, rep1, rep2 ✅ complete |
| gov_report | rep0, rep1 ⚠️ **missing rep2** |

The prefill-dominated task — where the compression-overhead claim lives — is complete. The
decode-heavy contrast is one repeat short. Job 20486457 re-runs gov_report alone on the normal
partition at a 1:30 wall.

Why it did not fit an hour: the two tasks differ by ~150× in decode, not ~1×. passage generates
**~3 tokens** (~1.3 s/example); gov_report generates **~442–457 tokens** (~17 s/example). gov_report
alone is ~61 min and cannot fit a 60 min cap even as its own slice.

## Probe result (passage only, job 20483594, n=18, 3 repeats)

| | accounted instrument | measured end-to-end |
|---|---|---|
| SnapKV | +2.0% | +1.5% |
| KIVI-2 | +5.8% | +6.3% |
| **VarRate** | **+44.0%** | **+46.7%** CI[+42.5, +54.6] |

Ordering matches the accounted instrument exactly (VarRate ≫ KIVI > SnapKV) and magnitudes track
closely.

**⚠️ But the pre-registered expectation is not met.** The runner states that with the L2 fix
(`empty_cache()` removed from the timing loop) VarRate's retrieval overhead should come in **≤ the
original's +41.8%**. Measured **+46.7%**, with the CI's lower bound (+42.5) also above +41.8. So the
hypothesis that the allocator artifact was inflating VarRate is **not supported** — removing it left
the overhead slightly higher, not lower. Confirm against the completed run before using this number.

## Files

`latency.json` (both tasks; gov_report has rep0/rep1 only), `latency_per_example.json`, and
`latency_partial_timeout_20478076.json` — a preserved snapshot of the timed-out job's artifact. That
snapshot doubles as a control for the gov_report rerun: its rep0/rep1 ran **warm** (after passage)
while the rerun's run **cold**, so if they agree, per-task allocator warm-up provably does not affect
the measurement.

## Logs

SLURM job → what it did:

- `20453498 latency_smoke`
- `20483594 probe_latency`
- `20478076 latency_ll_canon(TIMEOUT, partial)`
- `20486457 latency_gov_canon(PENDING)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
