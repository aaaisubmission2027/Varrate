# Floor phase boundary (review follow-up F5) — the r_min floor becomes active at κ ≈ 7.4%

Canonical env: pinned LongBench `2e9ade51`, canonical basis, kvpress `d689d7f`, query-agnostic,
`RUN_FRACTION=0.1` (~20 examples/task × 3 tasks), rank tracing on, both arms (`r_min=16` default and
`r_min=0`). Five budgets as five short slices (`submit_floor_phase.sh`, jobs 20481320-24, ~24 min each).

## The claim this replaces

App. `app:floor` reports "the floor never binds" from exactly two generous budgets (KR20, KR10). That
is open-ended: it cannot distinguish "the floor is decorative" from "we only tested where it happens
not to matter". This run bounds it.

## The threshold is derivable, not just measurable

`waterfill` saturates every coded token at the floor exactly when `B ≤ n_coded · r_min`
(`code/varrate_press.py`: `if B <= n * rmin: return torch.full(..., rmin)`), with
`B = D(κL − n_ref)`, `n_ref = ceil(L/stride) + recent-not-already-ref`, `D = 2·G·d_h = 2048`,
`r_min = 16`, `stride = 16`. Solving for κ:

```
κ* = (n_coded · r_min / D + n_ref) / L    →  7.73% @ L=8K,  7.44% @ 13K,  7.35% @ 16K,  6.98% as L→∞
```

At the measured mean context of this run (L = 13,873) that is **κ\* = 7.42%**.

## Measured (n_coded = 24.85M tokens per budget)

| κ | floor occupancy | mean rank | regime | saturation test | pre-registered test |
|---|---|---|---|---|---|
| 9% | 0.323% | 50.8 | onset | held | held |
| **8%** | **1.252%** | 29.0 | onset | held | **MISMATCH** |
| **7%** | **100.000%** | **16.0** | **SATURATED** | held | held |
| 6% | 100.000% | 16.0 | SATURATED | held | held |
| 5% | 100.000% | 16.0 | SATURATED | held | held |

**Both verdicts are reported deliberately.** The `>1% occupancy = binding` rule was fixed *before* the
sweep and is the pre-registered test: it holds at **4/5**, with KR8's 1.252% just over the line. The
saturation test (`occupancy = 100%` **and** `mean_rank = r_min`) holds at **5/5** and is the
better-posed one, because κ\* predicts *full* saturation and never claimed to predict partial
occupancy — but it was written *after* seeing the data, so it does not silently replace the first.
The analyzer prints both columns.

Either way the transition is sharp and lands where the formula says: **1.252% → 100.000% between KR8
and KR7**, with mean rank collapsing to exactly `r_min = 16.0`.

## Two independent thresholds show up in the accuracies alone

Below κ\*, `waterfill` returns `full(r_min)` — the *same* allocation for every budget — so the
compressed cache is bit-identical and accuracy must repeat exactly. It does:

| gov_report | KR9 | KR8 | KR7 | KR6 | KR5 |
|---|---|---|---|---|---|
| `varrate_krN` (r_min=16) | 23.67 | 23.39 | **23.45** | **23.45** | **23.45** |
| `varrate_rmin0_krN` | — | 23.64 | 23.31 | **22.60** | **22.60** |

The `r_min=0` arm has its own predicted threshold — it saturates when the budget itself goes
non-positive, i.e. `κ ≤ n_ref/L = 6.69%` — so it should repeat from **KR6** downward, one budget
lower than the default arm. It does. Two arms, two different predicted thresholds, both observed.

## Construction baseline (why "nonzero" is not "binding")

Salience is min-max normalised per forward pass, so the least-salient coded token of every pass lands
exactly at the floor even when the floor is entirely slack. That gives a floor of ~0.007–0.011%
occupancy at KR20/15/10 — nonzero but inert. Occupancy then rises as κ approaches κ\* from above
(0.011% → 0.323% at KR9 → 1.252% at KR8) before jumping to 100%.

## What to report

> The floor is slack down to κ ≈ 7.4% and becomes fully active below it, which is exactly where the
> water-filling budget `D(κL − n_ref)` falls below `n_coded · r_min`; we verify this at
> κ ∈ {9, 8, 7, 6, 5}%.

That is a bounded, falsifiable, *derived* claim, in place of an open-ended "never binds".

## Files

`kr{9,8,7,6,5}/results.json` + per-example dumps; `floor_phase_analysis.json` carries both verdicts
per budget. The rank traces themselves (2.3 GB of `.pt`) stay on scratch — regenerate with
`bash scripts/submit_floor_phase.sh`, then `python src/analyze_floor_phase.py --rmin 16 --point ...`.

## Logs

SLURM job → what it did:

- `20478885 floorphase_smoke`
- `20481320-24 floorphase_kr{9,8,7,6,5}`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
