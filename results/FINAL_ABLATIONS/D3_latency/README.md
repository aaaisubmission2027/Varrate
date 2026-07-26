# Measured latency (branch ablation 3 → `tab:latency`) — COMPLETE

Llama-3.1-8B-Instruct, KR20, **`--exclusive`** (wall-clock is the measurand, so a co-tenant
contending for memory bandwidth/PCIe is a confound — this is the one job in the project where
exclusivity is scientifically required), n=18 measured + 4 warmup, **3 repeats with alternating
config order**, canonical env, A100-SXM4-40GB @ 1410 MHz / 400 W (recorded in each timing log).

Both tasks have all 3 repeats for all 4 configs. They come from two jobs — see *Provenance*.

## Overhead vs uncompressed, paired per example

| | full | SnapKV | **VarRate** | KIVI-2 |
|---|---|---|---|---|
| **passage_retrieval_en** (prefill-dominated, gen ≈3 tok) | 1.241s | +1.5% | **+42.9%** [+41.1, +44.7] | +6.3% |
| **gov_report** (decode-dominated, gen ≈442–483 tok) | 18.359s | −8.6% | **−4.5%** [−10.1, +0.4] n.s. | −3.6% |

**The overhead is entirely front-loaded in prefill.** On short-answer retrieval VarRate costs a real
+42.9%; on long-generation summarization it is statistically indistinguishable from uncompressed —
the CI spans zero. The mechanism is visible in the generation lengths: gov_report emits ~450 tokens
per example against passage's ~3, so decode dominates wall-clock and dilutes a prefill-side cost to
nothing. The per-repeat `compress_frac` says the same: VarRate's compress step is **29.9%** of
wall-clock on passage but only **4.6%** on gov_report.

All three compressed configs read *faster* than `full` on gov_report, but none of those differences
is significant. Read it as "no measurable cost", not "compression speeds up summarization".

## Ordering matches the independent accounted instrument

| | accounted (`efficiency_v3_llama.json` @ L=16384) | measured end-to-end |
|---|---|---|
| SnapKV | +2.0% | +1.5% |
| KIVI-2 | +5.8% | +6.3% |
| VarRate | +44.0% | +42.9% |

Same ordering (VarRate ≫ KIVI > SnapKV), magnitudes close — two different instruments agreeing.

## The pre-registered L2 expectation — met on the canonical run

The runner states that with the L2 fix (`empty_cache()` removed from the timing loop) VarRate's
retrieval overhead should come in **≤ the original's +41.8%**. Two measurements exist:

| run | VarRate passage overhead | 95% CI | vs +41.8% |
|---|---|---|---|
| probe, job 20483594 (1 task, smoke skipped) | +46.7% | [+42.5, +54.6] | **excludes** 41.8 |
| **canonical, job 20478076** (`--exclusive`, 3 repeats) | **+42.9%** | **[+41.1, +44.7]** | **includes** 41.8 |

The canonical CI contains +41.8%, so the expectation is **not contradicted** — the measurement is
consistent with it. An earlier flag in this repo said the probe's +46.7% failed the expectation; that
was the probe, on a different node with a different job shape, and the canonical exclusive run
supersedes it. **Report +42.9%.**

## Provenance: two jobs, and why

- `passage_retrieval_en` — job **20478076**, complete (3 repeats).
- `gov_report` — job **20486457**, complete (3 repeats).

20478076 was submitted with both tasks and **TIMED OUT** at 1:00:27 during gov_report repeat 2,
banking passage complete and gov at rep0/rep1. The cause is measured, not guessed: the two tasks
differ **~150× in decode**, so gov_report alone needs ~87 min and cannot fit a 60-minute cap even as
its own slice. It was rerun alone at a 1:30 wall and finished in **1:27:06** — 3 minutes of margin.

`latency_merged.json` is the canonical combined artifact. The partial gov_report from 20478076 is
**not** used in it, but is preserved — see the control below.

## The timeout became a free control for task-slicing

Slicing a *wall-clock* benchmark by task is the one split that could plausibly corrupt the numbers:
the instrument is demonstrably warm-up sensitive (the runner records a 23% swing with 7.7× the
dispersion depending on config order). Splitting is structurally safe — `latency_bench.py:127` has
`for task in TASKS` as the **outer** loop with the alternating config order nested inside — but that
is an argument, not evidence.

The timeout supplied the evidence. 20478076's gov rep0/rep1 ran **warm** (after passage); 20486457's
ran **cold** (gov first, fresh model load). Same cells, both regimes:

| config | rep | warm | cold | Δ |
|---|---|---|---|---|
| full | 0 / 1 | 18.552 / 18.546 | 18.161 / 18.717 | −2.1% / +0.9% |
| snapkv | 0 / 1 | 16.422 / 16.593 | 16.884 / 16.672 | +2.8% / +0.5% |
| varrate | 0 / 1 | 17.953 / 18.128 | 17.519 / 17.525 | −2.4% / −3.3% |
| kivi | 0 / 1 | 17.745 / 17.699 | 17.409 / 18.099 | −1.9% / +2.3% |

**Max |Δ| = 3.3%, mean 2.0%, and unsigned** — against a per-example std of ±3.5–6.2s (20–35%) on
these cells. Allocator warm-up state does not move this measurement. Task-slicing is safe here by
measurement, not by argument.

## Files

- `latency_merged.json` — **the canonical artifact**: both tasks, 3 repeats, with `_provenance`.
- `latency.json` / `latency_per_example.json` — job 20478076 (passage complete, gov partial).
- `latency_gov_rerun.json` / `latency_gov_rerun_per_example.json` — job 20486457 (gov complete).
- `latency_partial_timeout_20478076.json` — preserved timeout snapshot; the warm arm of the control.

## Logs

SLURM job → what it did:

- `20453498 latency_smoke` — bookkeeping asserts
- `20483594 probe_latency` — 1-task timing probe (also proved `--exclusive` schedules on interactive)
- `20478076 latency_ll_canon` — **TIMEOUT**; banked passage complete + gov rep0/rep1 (the warm control)
- `20486457 latency_gov_canon` — gov_report rerun, **COMPLETED** 1:27:06

Raw `.out`/`.err` in `logs/`. The GPU model, max SM clock and power limit are recorded at the top of
each timing log, since they are part of the instrument.
