# Signal + allocation ablation (your ablations 3 & 4) — canonical rerun

Llama-3.1-8B-Instruct + Qwen2.5-7B-Instruct, KR20, both regimes, n=200/task, pinned LongBench
`2e9ade51`, canonical bases. Arms: `mass:waterfill` (the method), `fisher:waterfill` (alternative
salience signal), `random:waterfill` (signal destroyed, allocation kept), `mass:fixed` (signal kept,
allocation destroyed), and `pca` (flat codec). Significance: `scripts/significance_sigalloc_pex.py`.

## Fisher ties mass — the direction flips by model, which is what a tie looks like

| | passage | gov_report | musique |
|---|---|---|---|
| **Llama aware** — mass | 99.5 | 30.45 | 31.97 |
| **Llama aware** — fisher | 99.5 | 30.93 | 33.05 |
| **Qwen aware** — mass | 100.0 | 31.11 | 28.68 |
| **Qwen aware** — fisher | 100.0 | 30.70 | 27.25 |

Fisher is slightly ahead on Llama and slightly behind on Qwen. No consistent winner: the cheap mass
signal is not leaving anything on the table, which is the point of the ablation.

## Both halves of the method are load-bearing

| Llama agnostic | passage | gov_report | musique |
|---|---|---|---|
| `mass:waterfill` (method) | 98.0 | 29.95 | 30.06 |
| `random:waterfill` (no signal) | **68.0** | 29.72 | 30.94 |
| `mass:fixed` (no allocation) | 96.0 | 28.47 | 26.63 |
| `pca` (flat) | 53.5 | 30.21 | 29.75 |

Destroying the signal costs 30 points on passage; destroying variable allocation costs 3.4 on musique
and 1.5 on gov_report. Qwen agnostic is starker still: `random:waterfill` passage collapses to
**24.43** against the method's **98.25**.

## Qwen `passage = 100.0` restored

`sigalloc_pex_qwen/aware` gives `varrate_kr20 passage_retrieval_en = 100.0`, the cell the drifted
environment had reported lower.

## Cross-check

`sigalloc_pex_llama/aware` KR20 = `{99.5, 30.45, 31.97}` and `/agnostic` = `{98.0, 29.95, 30.06}` —
both bit-identical to the corresponding cells in the [negative-controls](../negative_controls_canonical/)
run, a separate job on a separate day.

## Files

`{llama,qwen}/{agnostic,aware}/pex_*.json` + `results.json`.

## Logs

SLURM job → what it did:

- `20433805 sigalloc_smoke`
- `20440568 sigalloc_ll_canon`
- `20440569 sigalloc_qw_canon`
- `20486664 verify_rest(bootstrap re-check)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
