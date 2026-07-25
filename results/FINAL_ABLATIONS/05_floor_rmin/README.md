# Floor r_min ablation (your ablation 5) — canonical rerun

Llama-3.1-8B-Instruct, **query-aware**, n=200/task, KR ∈ {10, 15, 20}, arms: default (`r_min=16`),
`rmin0` (floor removed), `s64` (stride 64), and `rmin0_s64`. Pinned LongBench `2e9ade51`, canonical
basis. Significance: `scripts/significance_floor_pex.py`.

## The floor is slack at KR20/KR10 — and at KR15, removing it is significantly BETTER

Paired-over-examples bootstrap (`scripts/significance_floor_pex.py`), pooled over 3 tasks, n=600:

| KR | rmin0 − default | 95% CI | verdict |
|---|---|---|---|
| 20 | +0.10 | [−0.09, +0.34] | tie |
| **15** | **+0.24** | **[+0.00, +0.55]** | **sig. BETTER** |
| 10 | +0.20 | [−0.52, +0.88] | tie |

At KR15 specifically, musique alone drives it: rmin0 − default = +0.61 [+0.05, +1.47], sig. better.
**"The floor is harmless" is too strong.** The defensible claim is narrower: the floor never *helps*
at any tested budget, and at one of three (KR15) removing it is measurably better, by a small margin
(+0.24 pooled). This does not overturn the paper's point — nothing here suggests the floor should be
published >0 — but "costs nothing" should read "does not help, and sometimes costs a little."

Raw means, for reference:

| KR20 | passage | gov_report | musique |
|---|---|---|---|
| `varrate_kr20` (r_min=16) | 99.5 | 30.45 | 31.97 |
| `varrate_rmin0_kr20` | 99.5 | 30.45 | 32.26 |

| KR10 | passage | gov_report | musique |
|---|---|---|---|
| `varrate_kr10` | 99.5 | 25.52 | 28.35 |
| `varrate_rmin0_kr10` | 99.5 | 25.62 | 28.85 |
| `varrate_s64_kr10` | 99.5 | 26.09 | 29.97 (s64−default pooled: tie, +0.73 [−0.28,+1.77]) |
| `varrate_rmin0_s64_kr10` | 99.5 | 26.10 | 30.66 (rmin0+s64−default pooled: tie, +0.96 [−0.12,+2.09]) |

This is what [F5](../floor_phase_canonical/) then explains mechanically: water-filling only saturates
at the floor below κ\* ≈ 7.4%, and every budget here (10–20%) is far above it — so the floor being
slack, and occasionally a small drag, is exactly what the closed-form predicts.

## ⚠️ Regime differs from F5

This ablation ran **query-aware at n=200/task**. The F5 phase-boundary sweep ran **query-agnostic at
n=20/task**. Both support the floor claim but are not directly comparable: κ\* depends on context
length L, and query-aware appends the question to the context, so aware runs have slightly larger L
and therefore slightly *lower* κ\*. The substantive conclusion survives either way — every published
budget is ≥10%, far above 7.4% in both regimes — but the two runs should not be cross-quoted as if
they were one sweep.

## Cross-check

The KR20 cell `{99.5, 30.45, 31.97}` is bit-identical to the same cell produced independently by
[negative controls](../negative_controls_canonical/), [signal/allocation](../signal_alloc_canonical/)
and the [rank-cap R1024 arm](../rankcap_aware_canonical/) — four separate jobs, same numbers.

## Files

`kr{10,15,20}/pex_*.json` + `results.json`. The rank traces (17 GB of `.pt`) stay on scratch.

## Logs

SLURM job → what it did:

- `20440973 floor_smoke`
- `20441586 floor_ll_canon`
- `20486664 verify_rest(bootstrap re-check)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
