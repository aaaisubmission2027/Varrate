# NIAH cross-model replication, Qwen (review follow-up F2)

Qwen2.5-7B-Instruct, same canonical environment as [D1](../D1_niah_longcontext_llama/): pinned
haystack `43e65341`, canonical basis `pca_bases_qwen.pt`, kvpress `d689d7f`, 2-GPU shard,
`NIAH_SEED=1234`, n=75/cell, STRICT OOM, `n_excluded=0` everywhere.

## The question

Does the paper's headline claim — VarRate degrades far less than selection under stress — hold on a
second model, or is it a Llama-specific artifact?

## Accuracy (KR20, n=75/cell)

| method | 16K | 32K |
|---|---|---|
| full (uncompressed) | 100.0 | 100.0 |
| SnapKV | **8.0** | **5.3** |
| **VarRate** | **85.3** | **77.3** |

## VarRate vs SnapKV, paired (same needle set → McNemar exact)

| cell | Δ (pp) | 95% CI | discordant b/c | p |
|---|---|---|---|---|
| 16K | **+77.3** | [+68.0, +86.7] | 58/0 | 6.9e-18 |
| 32K | **+72.0** | [+61.3, +82.7] | 54/0 | 1.1e-16 |

`b/c = 58/0` means every discordant example went VarRate's way and none went SnapKV's. **The claim
replicates on the second model roughly twice as strongly as on Llama** (Llama 32K: +30.7pp, b/c 23/0).

## Mechanism, visible in the depth breakdown

Qwen SnapKV retrieves essentially only when the needle sits at the very end:

```
L=16384: d10=6.7%  d30=0.0%  d50=0.0%  d70=0.0%  d90=33.3%
L=32768: d10=0.0%  d30=0.0%  d50=0.0%  d70=0.0%  d90=26.7%
```

That is the signature of query-agnostic selection keeping the recent tail. NIAH is genuinely
query-agnostic here: `pipe()` compresses the **context** before the question is appended, so
SnapKV's observation window never sees the query — the exact regime the main text says selection
cannot recover from.

## Scope limit: why Qwen stops at 32K

Qwen2.5-7B-Instruct has `max_position_embeddings=32768` and `rope_scaling=None` — a native 32K model.
Measured on the uncompressed model: `full @16K=100.0`, `@32K=100.0`, `@128K=0.0`. At 128K the
uncompressed model itself scores zero, so 64K/128K cells carry no headroom in which a
compression-induced effect could be observed and are not interpretable. Extending Qwen past 32K needs
YaRN (`rope_scaling` factor 4) — a model-configuration change, not a compression comparison.

## Files

`main/{full,snapkv,varrate}/` — the 3 config runs at 16K and 32K.

## Regenerating

```bash
python src/analyze_niah_scaling.py --pairs 32768:16384 \
  --group qwen=main/full,main/snapkv,main/varrate
```

## Logs

SLURM job → what it did:

- `20478366` niah_qwen_smoke
- `20478469`–`20478471` niah_qw_full / niah_qw_snapkv / niah_qw_varrate

Raw `.out`/`.err` in `logs/`.
