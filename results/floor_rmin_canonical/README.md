# Floor r_min ablation (your ablation 5) — canonical rerun

Llama-3.1-8B-Instruct, **query-aware**, n=200/task, KR ∈ {10, 15, 20}, arms: default (`r_min=16`),
`rmin0` (floor removed), `s64` (stride 64), and `rmin0_s64`. Pinned LongBench `2e9ade51`, canonical
basis. Significance: `scripts/significance_floor_pex.py`.

## Removing the floor costs nothing — it is slack at every published budget

| KR20 | passage | gov_report | musique |
|---|---|---|---|
| `varrate_kr20` (r_min=16) | 99.5 | 30.45 | 31.97 |
| `varrate_rmin0_kr20` | 99.5 | 30.45 | **32.26** |

| KR10 | passage | gov_report | musique |
|---|---|---|---|
| `varrate_kr10` | 99.5 | 25.52 | 28.35 |
| `varrate_rmin0_kr10` | 99.5 | 25.62 | **28.85** |
| `varrate_s64_kr10` | 99.5 | 26.09 | 29.97 |
| `varrate_rmin0_s64_kr10` | 99.5 | 26.10 | **30.66** |

At KR20 the floor-removed arm is *identical* on passage and gov_report and slightly ahead on musique.
The floor is not doing work at these budgets — which is what [F5](../floor_phase_canonical/) then
explains mechanically: water-filling only saturates at the floor below κ\* ≈ 7.4%, and every budget
here (10–20%) is far above it.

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
