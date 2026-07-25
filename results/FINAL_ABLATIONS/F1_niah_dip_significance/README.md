# NIAH dip significance (review follow-up F1) — the disputed cells, resolved at n=225

Llama-3.1-8B-Instruct, KR20, controlled NIAH protocol (fixed needle set per seed), 5 depths × 15
variants = **n=75/cell**, three independent seeds (1234, 5678, 9012) → **n=225** at each disputed
comparison. Analysis: `src/analyze_niah_scaling.py`.

## The reviewer's two "not significant" cells are both significant

| varrate_kr20 | Δ | 95% CI | b/c | n | p_holm |
|---|---|---|---|---|---|
| **dip** (64K vs 32K) | **−10.2pp** | [−14.2, −6.7] | **0/23** | 225 | **1.7e-06** |
| **recovery** (128K vs 64K) | **+10.2pp** | [+6.7, +14.2] | **23/0** | 225 | **1.7e-06** |

Perfectly symmetric and perfectly one-directional in both directions: 23 needles lost going into
64K, the same 23 recovered coming out. Not one needle moves the other way.

## The control that makes it compression-specific

| full (uncompressed) | Δ | b/c | n | p_holm |
|---|---|---|---|---|
| 64K vs 32K | −0.4pp | 0/1 | 225 | 1.00 |
| 128K vs 64K | +0.0pp | 1/1 | 225 | 1.00 |

The uncompressed model is flat across the same lengths on the same needles, so the dip is a property
of compression, not of the model at length. SnapKV shows the same shape far more violently
(−24.0pp dip, +46.2pp recovery, both n=225).

## Why the statistics were rebuilt

The needle set is *fixed per seed*, so example i at 32K/64K/128K is the same needle at the same
depth — the comparison is **paired**. The original used a two-proportion z-test (wrong family:
assumes independence, throws away the pairing) and tested each length against all others pooled,
which flags every length as significant including 16K/128K — an artifact of comparing a cell against
a bimodal mixture. This version uses McNemar's **exact** test (valid at the 100% boundaries several
cells sit on), a paired percentile bootstrap, and Holm correction across the family of 9 tests.

Pairing is **verified by fingerprint** (`md5` of the `(depth, num)` sequence) before any paired test
runs, and any seed whose needle sets differ across lengths is dropped loudly rather than silently
mispaired. That guard is what proves the per-length job slicing used for seed 9012 was safe: its
32K, 64K and 128K cells came from **three separate SLURM jobs**, and the analysis still reports
n=225 with all three seeds at n=75.

## Files

`dipcheck_analysis.json` (all 9 tests with CIs, b/c counts, per-seed coverage) and the per-cell
`pred_*.json` dumps for all 10 run directories: `main_{full,snapkv,varrate,kivi}`,
`dip_s5678_{full,snapkv,varrate}`, `dip_s9012_{full,snapkv,varrate}`.

## Logs

SLURM job → what it did:

- `20478322 dipcheck_smoke(FAILED -- caught the --out FileNotFoundError bug)`
- `20478332 dipcheck_smoke(COMPLETED after fix)`
- `20478385-89 dip_s5678/s9012_*`
- `20482725-26 dip_s9012_v_L32/L64`
- `20484545 dip_s9012_v_L128r(successful requeue after L128 timeout)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
