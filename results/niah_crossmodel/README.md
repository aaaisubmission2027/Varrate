# NIAH cross-model results (review follow-up F2, plus the Llama half of the same table)

Canonical environment throughout: pinned haystack `alessiodevoto/paul_graham_essays@43e65341`, canonical
PCA bases (`pca_bases_llama31.pt` / `pca_bases_qwen.pt`, never recalibrated), kvpress `d689d7f`, one
2-GPU shard (`NIAH_MAXMEM=10,10`) for every length, `NIAH_SEED=1234` (fixed needle set at every
length), n=75/cell (15 variants x 5 depths), STRICT OOM. Every cell here has `n_excluded=0`.

These are committed because the audit of the original NIAH work found it had **no tracked artifacts at
all** — `tab:niah`'s numbers existed only in the paper. Everything below regenerates from these files.

## Accuracy (KR20, n=75/cell)

| method | Llama 16K | 32K | 64K | 128K | Qwen 16K | 32K |
|---|---|---|---|---|---|---|
| full (uncompressed) | 98.7 | 100.0 | 98.7 | 98.7 | 100.0 | 100.0 |
| SnapKV | 100.0 | 69.3 | 48.0 | 100.0 | **8.0** | **5.3** |
| **VarRate** | 100.0 | 100.0 | 92.0 | 100.0 | **85.3** | **77.3** |
| KIVI-2 (reference) | 100.0 | 98.7 | 100.0 | 100.0 | — | — |

Llama reproduces the paper's `tab:niah` exactly for `full` and `varrate`; SnapKV differs only at 32K
(69.3 vs 66.7), a 2-example borderline shift documented in the audit.

## VarRate vs SnapKV, paired at the same length (same needle set -> McNemar exact)

| cell | Δ (pp) | 95% CI | discordant b/c | p |
|---|---|---|---|---|
| Qwen 16K | **+77.3** | [+68.0, +86.7] | 58/0 | 6.9e-18 |
| Qwen 32K | **+72.0** | [+61.3, +82.7] | 54/0 | 1.1e-16 |
| Llama 64K | +44.0 | [+33.3, +54.7] | 33/0 | 2.3e-10 |
| Llama 32K | +30.7 | [+20.0, +41.3] | 23/0 | 2.4e-07 |

`b/c = 58/0` means every discordant example went VarRate's way and none went SnapKV's. The paper's
load-bearing claim (VarRate degrades far less than selection under stress) replicates on the second
model roughly twice as strongly as on the first.

## Mechanism, visible in the depth breakdown

Qwen SnapKV retrieves essentially only when the needle sits at the very end:

```
L=16384: d10=6.7%  d30=0.0%  d50=0.0%  d70=0.0%  d90=33.3%
L=32768: d10=0.0%  d30=0.0%  d50=0.0%  d70=0.0%  d90=26.7%
```

That is the signature of query-agnostic selection keeping the recent tail. NIAH is genuinely
query-agnostic for the press here: `pipe()` compresses the **context** before the question is
appended, so SnapKV's observation window never sees the query — the exact regime the main text says
selection cannot recover from.

## Scope limit: why Qwen stops at 32K

Qwen2.5-7B-Instruct has `max_position_embeddings=32768` and `rope_scaling=None`; it is a 32K model.
Measured on the uncompressed model: `full @16K=100.0`, `@32K=100.0`, `@128K=0.0`. At 128K the
uncompressed model itself scores zero, so 64K/128K cells carry no headroom in which a
compression-induced effect could be observed and are not interpretable. Extending Qwen to 128K needs
YaRN (`rope_scaling` factor 4), which is a model-configuration change and would have to be stated as
such. Llama-3.1-8B has `max_position_embeddings=131072` with YaRN-style scaling built in, which is why
its sweep to 128K is valid.

## Regenerating

```bash
python src/analyze_niah_scaling.py --pairs 32768:16384 \
  --group llama=results/niah_crossmodel/llama/full,results/niah_crossmodel/llama/snapkv,results/niah_crossmodel/llama/varrate \
  --group qwen=results/niah_crossmodel/qwen/full,results/niah_crossmodel/qwen/snapkv,results/niah_crossmodel/qwen/varrate
```

`crossmodel_analysis.json` is that command's output (per-length Wilson CIs, paired McNemar +
bootstrap per length pair, Holm-corrected, with provenance). Runs: `submit_niah_parallel.sh` (Llama),
`submit_niah_qwen.sh` (Qwen).
