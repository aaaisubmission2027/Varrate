# Basis-rank cap R sweep, canonical — QUERY-AGNOSTIC arm (branch-ablation #4 -> tab:rankcap)

**⚠️ Superseded — the primary D4 result is one directory up: [`../`](../).** These are the
**query-agnostic** results (job 20461318). The paper's `tab:rankcap` is **query-aware**
(TechnicalAppendix.tex:1111: "Llama-3.1-8B, query-aware, the same 3-task subset used in Appendix
app:floor"). I set `QUERY_AWARE=0` on the mistaken belief that the floor ablation this cross-checks
was agnostic — it is not. **These numbers therefore do not replace `tab:rankcap`**; the aware rerun
in the parent directory does. They are kept because rank-cap behaviour under the reuse regime is a
legitimate extra arm, and because this run is what validated the machinery (the R1024-no-op acid and
the extended-basis rank verification below).

Canonical env: pinned LongBench `2e9ade51`, canonical basis, kvpress `d689d7f`, KR20, n=200/cell.

## Machinery validation (this is what the run establishes)

| check | result |
|---|---|
| **R1024 is a mathematical no-op** (`min(1024,1024)`) → must equal plain `varrate_kr20` in the same regime | **98.0 / 29.95 / 30.06** vs canonical agnostic `varrate_kr20` **98.0 / 29.95 / 30.06** — **exact** |
| extended basis genuinely rank-2048, not a silent degeneration to 1024 | `VERIFY_OK`: top-1024 subspace matches (worst cos 1.000000) **and** `layers_extended=32/32` |
| R2048 arm distinct from R1024 | 97.0 / 29.21 / 27.32 vs 98.0 / 29.95 / 30.06 — different, so the 2048 rows are real |

That second row is the point of the `CALIB_MAXRANK` fix: main's calibrator previously hardcoded
`MAXRANK=1024`, so the "extended" basis would have had 1024 rows and the R=2048 arm would have
silently been R=1024 — while the original verifier, which only compared rows [0:1024], would still
have passed.

## Results (query-agnostic, KR20, n=200)

| R | passage | gov | musique |
|---|---|---|---|
| 256 | 51.0 | 29.72 | 28.95 |
| 512 | 94.5 | 30.57 | 31.16 |
| 1024 (shipped default) | 98.0 | 29.95 | 30.06 |
| 2048 (= D, no cap) | 97.0 | 29.21 | 27.32 |

Shape matches the paper's aware curve qualitatively: a clear cost at R=256 on retrieval, most of it
recovered by R=512, and **R=2048 does not beat R=1024 on any task** — the paper's claim that the
shipped cap leaves nothing on the table. The agnostic regime is harsher in absolute terms (agnostic
`pca_kr20` is 53.5 vs 87.5 aware), which is why R=256 reads 51.0 here against 90.0 in the paper.

## Reproducing

```bash
sbatch scripts/run_rankcap_llama_canonical.sh          # now query-AWARE; writes rankcap_pex_llama_aware
python scripts/verify_rank2048_basis.py \
  /path/to/team_workdir/pca_bases_llama31.pt /path/to/team_workdir/pca_bases_llama31_r2048.pt
```
