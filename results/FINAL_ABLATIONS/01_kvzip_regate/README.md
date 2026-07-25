# KVzip re-gate (your ablation 1) — canonical rerun

Llama-3.1-8B-Instruct + Qwen2.5-7B-Instruct, KR20, both regimes (`agnostic`/`aware`), n=200/task,
pinned LongBench `2e9ade51`, canonical bases, kvpress `d689d7f`. Paired-over-examples bootstrap:
`scripts/significance_kvzip_pex.py`.

## Result: 3 ties + 1 significant loss — report it this way

**VarRate ties KVzip in three of four cells and loses significantly on Qwen in the query-agnostic
regime.** That is the claim to make. Per cell, paired over the same 200 examples (n=600/cell):

| cell | meanΔ (VarRate − KVzip) | 95% CI | verdict |
|---|---|---|---|
| Llama agnostic | +0.88 | [−1.39, +3.20] | tie |
| Llama aware | −0.03 | [−1.47, +1.44] | tie |
| **Qwen agnostic** | **−4.64** | **[−7.12, −2.17]** | **VarRate significantly WORSE** |
| Qwen aware | +0.52 | [−1.13, +2.19] | tie |

## ⚠️ Do not lead with the pooled number — it is the fragile part

Pooling the four cells gives **−0.82 [−1.83, +0.17]**, a tie. It is reported here for completeness
and because the earlier literature on this ablation quoted a pooled figure, but it should not be the
headline: the pool is dominated by the single non-tie cell, and
`scripts/significance_kvzip_pex.py` prints that warning in its own output.

The concrete reason this matters — the pooled figure is what made an environment artifact look like a
scientific result:

| | drifted env (`/path/to/personal_workdir/`) | **canonical (this run)** |
|---|---|---|
| Llama agnostic | +0.95 tie | +0.88 tie |
| Llama aware | −0.55 tie | −0.03 tie |
| Qwen agnostic | −5.06 **worse** | −4.64 **worse** |
| Qwen aware | −0.04 tie | +0.52 tie |
| **pooled** | **−1.18 [−2.20, −0.16] → "sig. WORSE"** | **−0.82 [−1.83, +0.17] → TIE** |

**All four per-cell verdicts are identical across the two environments.** Only the pooled value moved
— by 0.36 — and that was enough to carry its CI across zero and flip the reported verdict from
"VarRate is significantly worse than KVzip" to "tie". The drift was a small systematic offset, not
noise in the individual measurements; the aggregate is simply what was sensitive to it.

So: **−0.82 supersedes −1.18** (canonical env is authoritative — pinned LongBench rev, bases never
recalibrated mid-run, kvpress pinned at `d689d7f`), and the per-cell framing is what survives either
environment. The drifted output is preserved on `the ablation branch` at `results/kvzip_pex_bootstrap.txt`
if the comparison needs to be re-checked.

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
