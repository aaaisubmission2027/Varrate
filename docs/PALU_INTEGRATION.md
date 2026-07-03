# Palu baseline integration (Llama-3.1)

Palu (Chang et al., *"Palu: KV-Cache Compression with Low-Rank Projection"*, ICLR 2025) is the
canonical **published training-free low-rank codec** — our most important codec baseline. We run it
on the **same model** as VarRate (Llama-3.1-8B-Instruct) for a fair head-to-head.

## Challenge
Palu pins `transformers==4.37.2`, which **predates Llama-3.1's `llama3` RoPE scaling**: its config
validator rejects the 5-field `rope_scaling`, and `_init_rope` can't build it. So Palu can't load
Llama-3.1 as-is. Palu subclasses the standard `LlamaForCausalLM` and only swaps the k/v projections
for low-rank modules — it does **not** reimplement attention/RoPE — so the clean fix is a load-time shim.

## Fix (all in `utils.load_model_and_tokenizer`)
1. **Neutralize** the strict `_rope_scaling_validation` (both the HF `LlamaConfig` and Palu's config).
2. **Build** the model with `rope_scaling=None` (default RoPE, so `_init_rope` doesn't error).
3. **Inject** the exact `llama3`-scaled `inv_freq` into every rotary module:
   ```python
   low_freq_wavelen = old_ctx / low_freq_factor;  high_freq_wavelen = old_ctx / high_freq_factor
   wavelen = 2*pi / inv_freq
   new = where(wavelen > low_freq_wavelen, inv_freq/factor, inv_freq)
   smooth = (old_ctx/wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
   new = where(is_medium, (1-smooth)*new/factor + smooth*new, new)
   ```
   then refresh each module's cos/sin cache.
4. **Restore** `model.config.rope_scaling` after injection, so a *dumped/compressed* config keeps llama3 rope.

## Fairness patches (`run_long_bench.py`)
- Apply the **Llama-3.1 chat template** in `build_chat` (matches the VarRate eval).
- Load LongBench from the **cached parquet** offline; remap its `question` column → `input`.
- Register the model's max length in `config/model2maxlen.json`.

## Sanity gate (the go/no-go)
Run the **uncompressed** model through the fully patched pipeline; it must reproduce the full-cache score.
Result: **passage_retrieval = 99.5** (≈ VarRate `full` = 100) → the RoPE port is numerically faithful,
so compressed Palu numbers are trustworthy. Log confirms `injected llama3 RoPE into 32 rotary modules`.

## Reproduce
1. Isolated conda env with `transformers==4.37.2` (+ `PYTHONNOUSERSITE=1` to avoid user-site pollution).
2. Apply the `utils.py` shim + `run_long_bench.py` patches above.
3. `scripts/palu/palu_sanity.sh` (gate), then `scripts/palu/palu_run.sh <ratio>` (compress at
   `param_ratio_target` = 0.15/0.20/0.25 + eval passage/musique/gov). Bit-width kept fp16 (pure low-rank).
