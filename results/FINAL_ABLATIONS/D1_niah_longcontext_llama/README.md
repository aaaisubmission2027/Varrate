# NIAH long-context, Llama (branch ablation 1 → `tab:niah`)

Llama-3.1-8B-Instruct, canonical environment: pinned haystack
`alessiodevoto/paul_graham_essays@43e65341`, canonical PCA basis (`pca_bases_llama31.pt`, never
recalibrated), kvpress `d689d7f`, one 2-GPU shard (`NIAH_MAXMEM=10,10`) for every length,
`NIAH_SEED=1234` (fixed needle set at every length, so cells at different lengths are paired),
n=75/cell (15 variants × 5 depths), STRICT OOM. Every cell has `n_excluded=0`.

Committed because the audit of the original NIAH work found **no tracked artifacts at all** —
`tab:niah`'s numbers existed only in the paper. Everything below regenerates from `main/`.

## Accuracy (KR20, n=75/cell)

| method | 16K | 32K | 64K | 128K |
|---|---|---|---|---|
| full (uncompressed) | 98.7 | 100.0 | 98.7 | 98.7 |
| SnapKV | 100.0 | 69.3 | 48.0 | 100.0 |
| **VarRate** | 100.0 | 100.0 | 92.0 | 100.0 |
| KIVI-2 (reference) | 100.0 | 98.7 | 100.0 | 100.0 |

Reproduces the paper's `tab:niah` exactly for `full` and `varrate`; SnapKV differs only at 32K
(69.3 vs 66.7), a 2-example borderline shift documented in the audit. Re-confirmed independently by
`verify_rest` (job 20486664, see `logs/`) on 2026-07-25.

## The 64K dip is not a one-off — third needle seed (777) in `seed777/`

| 64K | seed 1234 | seed 5678 | **seed 777** |
|---|---|---|---|
| full | 98.7 | 100.0 | 100.0 |
| SnapKV | 48.0 | 53.3 | 53.3 |
| VarRate | 92.0 | 85.3 | 93.3 |

Every seed dips at 64K and recovers to 100.0 at 128K; `full` never moves — the control that makes it
a compression effect rather than a length effect. See [F1](../F1_niah_dip_significance/) for the
statistical treatment (paired McNemar across all 3 seeds, n=225).

## VarRate vs SnapKV at 64K, paired (same needle set → McNemar exact)

| cell | Δ (pp) | 95% CI | discordant b/c | p |
|---|---|---|---|---|
| 64K | +44.0 | [+33.3, +54.7] | 33/0 | 2.3e-10 |
| 32K | +30.7 | [+20.0, +41.3] | 23/0 | 2.4e-07 |

## Files

`main/{full,snapkv,varrate,kivi}/` — the 4 config runs across all 4 lengths.
`seed777/{full,snapkv,varrate}/` — the third needle-seed variability check at 64K/128K only.

## Regenerating

```bash
python src/analyze_niah_scaling.py --pairs 65536:32768 \
  --group llama=main/full,main/snapkv,main/varrate
```

## Logs

SLURM job → what it did:

- `20450460` niah_smoke (FAILED, pre-fix)
- `20451439` niah_smoke (COMPLETED)
- `20453221`–`20453224` niah_full / niah_snapkv / niah_kivi / niah_varrate (main, all 4 lengths)
- `20481325`–`20481327` seed2_full / seed2_snapkv / seed2_varrate (third needle seed, 777, at 64K/128K)
- `20486664` verify_rest (D1's tab:niah reproduction re-check)

Raw `.out`/`.err` in `logs/`.
