# Aggressive-budget sweep KR8-12, canonical (branch-ablation #2 -> tab:aggbudget)

Canonical env: pinned LongBench `2e9ade51`, canonical bases (never recalibrated), kvpress `d689d7f`,
query-aware, n=200/cell. Run as 6 short KR-slices (`submit_aggsweep_slices.sh`, jobs 20465102-07);
slices pool exactly because per-`(tag,task)` pex files never collide across budgets.

## Acids (same-env priors that had to reproduce exactly) — all passed

| acid | expected | measured |
|---|---|---|
| KIVI-2 Llama (basis-independent) | 100.0 / 35.25 / 30.22 | **100.0 / 35.25 / 30.22** |
| KIVI-2 Qwen | 94.95 / 33.33 / 30.82 | **94.95 / 33.33 / 30.82** |
| `pca_kr10` Llama (vs our own floor job) | 87.0 / 25.04 / 18.76 | **87.0 / 25.04 / 18.76** |
| `varrate_kr10` Llama | 99.5 / 25.52 / 28.35 | **99.5 / 25.52 / 28.35** |

The KIVI cells matter beyond the acid: the paper prints this same basis-independent measurement
**twice with different values** — 28.9 in the `app:aggbudget` prose vs 30.2 in `tab:kivi` (Llama
musique). The canonical value is **30.22**, so the prose figure is the drifted one.

## Accuracy (passage / gov / musique, n=200)

| model | method | KR8 | KR10 | KR12 |
|---|---|---|---|---|
| Llama | SnapKV | 100 / 24.98 / 26.90 | 100 / 25.89 / 27.62 | 99.5 / 26.59 / 28.87 |
| Llama | **VarRate** | 95.0 / 24.46 / 20.98 | 99.5 / 25.52 / 28.35 | 99.5 / 26.79 / 31.71 |
| Llama | flat | 90.22 / 23.95 / 16.42 | 87.0 / 25.04 / 18.76 | 87.0 / 26.70 / 23.19 |
| Qwen | SnapKV | 99.33 / 25.48 / 24.40 | 100 / 26.39 / 24.58 | 100 / 27.36 / 25.67 |
| Qwen | **VarRate** | **29.12** / 20.91 / 3.97 | 98.83 / 27.26 / 19.65 | 99.5 / 28.57 / 26.26 |
| Qwen | flat | **29.29** / 20.53 / 4.09 | 37.3 / 23.00 / 4.15 | 46.0 / 24.97 / 4.18 |
| both | KIVI-2 (ref) | L 100/35.25/30.22 · Q 94.95/33.33/30.82 | — | — |

## Paired significance (McNemar-style paired bootstrap over the same 200 examples)

`significance_aggsweep_pex.py` pools the three tasks per contrast (n=600). This upgrades claims the
paper could only eyeball from overlapping unpaired CIs:

| claim in the paper | canonical paired result | verdict |
|---|---|---|
| "at keep-8%, SnapKV matches or beats VarRate" | Llama **−3.81** [−5.72,−1.95]; Qwen **−31.74** [−35.23,−28.31] | **confirmed, significant on both** |
| "VarRate recovers parity by keep-10% (Llama)" | Llama KR10 **−0.05** [−1.26,+1.19] | **confirmed — a true tie** |
| "...and keep-12% (Qwen)" | Qwen KR10 −1.74 (still behind) → KR12 **+0.43** [−0.84,+1.74] | **confirmed — parity exactly at KR12** |
| "on Qwen at KR8 VarRate collapses to flat's level" | Qwen KR8 VarRate−flat **+0.03** [−0.45,+0.45] | **stronger than stated: statistically indistinguishable from flat** |
| "still beats the flat codec throughout" | Llama +3.29/+7.53/+7.04, Qwen +27.10/+26.39 — all significant | **holds, except Qwen KR8 (the collapse cell)** |
| KIVI-2 wins summarization | VarRate@KR12 − KIVI pooled −2.49 (L) / −1.59 (Q), driven by gov (−8.46 L) | **confirmed** |

Full output: `aggsweep_significance.txt`.

## Reproducing

```bash
bash scripts/submit_aggsweep_slices.sh                 # 6 slices
python scripts/significance_aggsweep_pex.py            # paired tests (globs the kr* subdirs)
```

## Logs

SLURM job → what it did:

- `20451440 aggsw_smoke`
- `20465102-04 aggsw_ll_kr{8,10,12}`
- `20465105-07 aggsw_qw_kr{8,10,12}`
- `20486664 verify_rest(reproduced byte-for-byte)`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
