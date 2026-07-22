# Option B — Store-Compressed Serving: measured results

Turns VarRate's *analytical* memory footprint into a *measured, resident* one, by serving the cache
store-compressed (coefficients + anchors + per-token ranks resident, reconstruct each layer before attention)
instead of reconstruct-in-place. Answers reviewer weakness #1 ("no realized runtime memory reduction").

All runs: Llama-3.1-8B / Qwen2.5-7B / Mistral-7B, **A100**, 16K context, KR20 (matches the paper's cost table).

## 1. Memory (three models) — `logs/storeB_{20392162,qwen_20392245,mistral_20392246}.out`

| model | full KV | fp32 store | fp16 store | max\|Δ\| (fp32) | reconstruction |
|---|---|---|---|---|---|
| Llama-3.1-8B | 2.15 GB | 0.86 GB (**2.5×**) | 0.43 GB (**5×**) | **0** (bit-identical) | 234 ms/tok |
| Qwen2.5-7B | 0.94 GB | 0.38 GB (**2.5×**) | 0.19 GB (**5×**) | **0** | 112 ms/tok |
| Mistral-7B | 2.15 GB | 0.86 GB (**2.5×**) | 0.43 GB (**5×**) | **0** | 233 ms/tok |

- **fp32 store is bit-identical** (`max|Δ|=0`) on all three models → the paper's accuracy tables transfer with no rerun.
- **fp16 store = the paper's 20% budget (5×)**; not bit-identical (coefficient rounding), accuracy validated below.
- The `CROSS_CHECK=1` pass asserts this mirror reproduces the shipped `varrate_press.py` codec byte-for-byte.
- Reconstruction (unfused fp32) is the trade-off cost; a fused latent-attention kernel amortizes it.

## 2. fp16-store accuracy (Llama, n=200 each) — `results/*.json`, `logs/fp16acc_*.out`

| task | fp32 in-place | fp16 store | Δ | 95% CI | verdict |
|---|---|---|---|---|---|
| passage_retrieval_en | 99.50 | 99.50 | +0.00 | ±0.98 | within noise |
| musique | 31.97 | 32.05 | +0.08 | ±5.93 | within noise |
| gov_report | 30.45 | 30.42 | −0.03 | ±0.69 | within noise |

**fp16 store preserves accuracy on all three tasks.** The `fp32_inplace` column reproduces the committed
`varrate_kr20` numbers (99.5 / 32.0 / 30.4), so the harness is faithful.

## Files
- `varrate_store_press.py` — store-compressed press (memory + bit-identity measurement). Imports the paper codec read-only.
- `run_storecompressed.py` / `.sh` — memory + bit-identity + reconstruction-latency driver (the §1 table).
- `varrate_fp16store_press.py` — subclasses the eval-dir `varrate_press.py`, rounds coefficients + exact tokens to fp16.
- `run_fp16_accuracy.py` / `.sh` — fp16-store vs fp32-inplace accuracy on the same examples (the §2 table).
- `selftest_geometry.py` — CPU geometry self-test (fractional-rank packing/reconstruction, `max|Δ|=0` at fp32).
- `results/` — the 6 accuracy JSONs. `logs/` — all SLURM `.out`/`.err`.

## Where this lands in the paper
- Main body **§4.4 (Cost)**, paragraph "Realizing the saving as resident memory".
- Technical appendix **App. `storecompressed`** + table `tab:storecompressed` (the per-model §1 numbers).
