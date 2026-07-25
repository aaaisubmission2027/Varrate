# KVzip re-gate (your ablation 1) — canonical rerun

Llama-3.1-8B-Instruct + Qwen2.5-7B-Instruct, KR20, both regimes (`agnostic`/`aware`), n=200/task,
pinned LongBench `2e9ade51`, canonical bases, kvpress `d689d7f`. Paired-over-examples bootstrap:
`scripts/significance_kvzip_pex.py`.

## The claim this re-gates

The drifted run reported VarRate **−1.18 vs KVzip** and read it as a loss. The canonical rerun does
not reproduce a uniform loss.

| cell | meanΔ (VarRate − KVzip) | 95% CI | verdict |
|---|---|---|---|
| Llama agnostic | +0.88 | [−1.39, +3.20] | tie |
| Llama aware | −0.03 | [−1.47, +1.44] | tie |
| **Qwen agnostic** | **−4.64** | **[−7.12, −2.17]** | **VarRate significantly WORSE** |
| Qwen aware | +0.52 | [−1.13, +2.19] | tie |
| pooled (4 cells, n=2400) | −0.82 | [−1.83, +0.17] | tie |

## ⚠️ Report this per-cell, NOT pooled

The pooled −0.82 is a **tie**, but it is dominated by the single non-tie cell — the analyzer prints
that warning itself. The honest headline is **3 ties + 1 significant loss (Qwen agnostic)**, not
"TIE". Quoting only the pooled number hides a real, significant loss on Qwen in the query-agnostic
regime.

## Acid

`snapkv_kr20 qasper aware = 44.11` reproduces exactly (`kvzip_pex_llama/aware`).

## Files

`{llama,qwen}/{agnostic,aware}/pex_*.json` — per-example score vectors, which is what the paired
bootstrap consumes — plus each run's `results.json`.

## Logs

SLURM job → what it did:

- `20432563 kvzip_ll_canon`
- `20432565 kvzip_qw_canon`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
