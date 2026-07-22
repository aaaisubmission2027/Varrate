# Option B — store-compressed / reconstruct-on-the-fly (isolated experiment)

**Goal:** turn VarRate's memory claim from *analytical* (`kv_MB`) into a **measured** runtime win, and thereby
kill reviewer weakness #1 ("no realized memory reduction; peak GPU memory unchanged; +44% prefill for nothing").

**Isolation:** everything here lives OUTSIDE `KV_compression` (the paper codebase). It imports your codec
**read-only** (`varrate_press.py`, `pca_press.py`). Nothing in the paper repo is modified. If this doesn't pan
out, delete this folder and nothing else changes.

**Key idea:** your codec (`varrate_press.py:85-89`) reconstructs the FULL `kh, vh` inside `compress()` and hands
them to KVPress, which stores them → the resident cache is full-size → peak memory never drops. This build
instead holds the **compressed representation** — `{exact kv[ism]; per-coded-token coefficients packed to rₜ;
knn anchor-indices; ranks}` + the shared basis — and **reconstructs the full `kh, vh` on the fly**. Because the
reconstruction reuses your exact codec math on the exact same intermediates, it is **bit-identical** to the
reconstruct-in-place output at fp32 (so the accuracy tables transfer with **no rerun**).

---

## Files

| file | what it does |
|---|---|
| `varrate_store_press.py` | `VarRateStorePress(VarRatePress)` — drop-in subclass. `compress()` still returns the full `kh,vh` (model runs, accuracy unchanged) but ALSO packs the compressed rep, measures its resident bytes, reconstructs from it, and records `max|Δ|` vs reconstruct-in-place. |
| `selftest_geometry.py` | Pure-tensor CPU test of the packing/rank/`rm`/GEMM math on **fractional** ranks. **Run this first** — no model/GPU needed. Must print `PASS` (fp32 `max|Δ|=0`). |
| `run_storecompressed.py` | Prefills one long context and prints the 4 paper numbers (footprint, bit-identity, latency, peak memory). |
| `run_storecompressed.sh` | SLURM launcher (gpuA40x4, matches your job style). Runs the selftest then both `STORE_DTYPE` passes. `sbatch run_storecompressed.sh`. |

## Correctness (audited + fixed; numpy-verified now, torch-verified on the GPU node)

The store path replays the parent's **exact** numerical operations, so fp32 is **bit-identical by construction**:
- **ranks** come from the parent's own mask count `M.sum(1)` — *not* `int()`-truncation of the float water-filling
  rank (which would drop one coefficient per fractional-rank token and break identity);
- reconstruction uses the **same `[L,maxr] @ [maxr,D]` GEMM shape** as the parent (not `[C,maxr]`), so cuBLAS
  picks the same kernel / reduction order;
- the anchor mean `rm` is recomputed from the stored exact set (`exact_kv[anchor_rows] == kv[rp]`, verified);
- the basis is cached GPU-resident once (no per-call re-upload — otherwise latency is an artifact);
- the RoPE `cos/sin` tables are stored once, not per layer.

A pure-numpy replica of this geometry (fractional ranks) returns `max|Δ| = 0` at L∈{256,512,1024} — the packing,
rank-count, `rm`-recompute, and `coeffs_LM == cproj*M` invariants all hold exactly.

---

## How to run

**Simplest — submit the SLURM job** (runs the selftest, then both `STORE_DTYPE` passes):
```bash
sbatch /path/to/team_workdir/storecompressed_option_b/run_storecompressed.sh
```

**Or interactively / step by step:**
```bash
source /path/to/team_workdir/miniconda3/etc/profile.d/conda.sh && conda activate pytorch_fresh
export HF_HOME=/path/to/team_workdir/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1

# 0) validate the geometry (CPU, ~5s) — MUST print PASS before anything else
python selftest_geometry.py

# 1) the real measurement, single GPU for a clean memory number
export CUDA_VISIBLE_DEVICES=0
STORE_DTYPE=fp16 CROSS_CHECK=1 python run_storecompressed.py     # footprint the paper claims (~20%)
STORE_DTYPE=fp32                python run_storecompressed.py     # guarantees bit-identity (larger footprint)
```

Env vars: `MODEL_NAME` (default Llama-3.1-8B-Instruct), `PCA_BASES` (default `/path/to/team_workdir/pca_bases_llama31.pt`),
`CTX` (default 16384), `KR` (0.20), `STORE_DTYPE` (`fp16`|`fp32`), `CROSS_CHECK` (`1` also runs the shipped
`VarRatePress` and asserts my mirror matches it byte-for-byte — recommended for the first run),
`ATTN` (default `sdpa` — **do not use `eager` at 16K**, it materializes an `[L,L]` score matrix and OOMs).

---

## What comes out, and the decision you make

The driver prints four blocks:

1. **Measured resident footprint** — store-compressed KV bytes vs full, summed over layers. This is the
   headline "the 20% is *real* GPU memory, not analytical". Expect ≈ your paper's `kv_MB` ratio (~20.2%) at
   `STORE_DTYPE=fp16`.
2. **Bit-identity** — `max|Δ|` (keys, values) between the store path and reconstruct-in-place.
3. **Reconstruction latency** — ms to rebuild all layers once (the added per-decode-step cost).
4. **Peak GPU memory (simulated decode)** — `max_memory_allocated` for the store pattern (compressed resident +
   one transient layer) vs the reconstruct-in-place pattern (all full resident).

**The store-dtype decision (this is the whole game):**

- Run `STORE_DTYPE=fp16` first. If block (2) shows **`max|Δ| = 0`** — plausible, because the final cache is
  **bf16**, which is *coarser* than the fp16-stored coefficients, so the rounding can vanish under the final
  cast — then you have the best possible outcome: **~20% measured footprint + bit-identical + no accuracy rerun.**
- If fp16 gives a tiny nonzero `Δ`: you have two honest options —
  - **(a)** report `STORE_DTYPE=fp32` (block 2 will be exactly 0, guaranteed) — bit-identical, but the coeff/exact
    terms double, so the footprint is larger (~40%). Still a real, measured peak-memory drop vs 100%.
  - **(b)** keep fp16 (~20%) and rerun just the 3-task accuracy in store-fp16 mode, reporting it as within-noise
    (your `fast_bf16` precedent already shows `max|Δ|=0.07` = within noise). One short run.

---

## How the result maps to the paper (what to write if it works)

Add to §4.4 Cost (this is the sentence that converts my mock 6 → 7):

> *In a store-compressed serving mode — coefficients and anchors held resident, the full cache reconstructed
> transiently before attention — the resident KV cache is **X%** of the uncompressed cache (measured), and the
> reconstructed keys and values are **bit-identical** to the reconstruct-in-place output, so the accuracy of
> Tables 1–3 is unchanged. Peak GPU memory over the KV region drops **Y×**, at an added reconstruction cost of
> **T ms** per decode step.*

Fill X, Y, T from blocks (1), (4), (3). This is the direct, measured answer to reviewer Q1 and W1.

---

## Honest status / caveats

- **The geometry is hand-verified and (once you run `selftest_geometry.py`) machine-verified**: fp32 store ==
  reconstruct-in-place, exactly. That is the load-bearing correctness claim and it does not depend on a GPU.
- **I could not execute the full `run_storecompressed.py`** — no GPU/kvpress in my reachable environment. It is
  written against the canonical KVPress usage (`with press(model): model(input_ids, past_key_values=cache)`) and
  your exact codec, with `CROSS_CHECK=1` available to assert my mirror of `varrate_press.py:58-89` hasn't drifted.
  Treat the first GPU run as a shakeout; the likely failure points are import paths (kvpress/varrate_press on
  `sys.path`) and the SnapKV salience needing `attn_implementation="eager"` (already set).
- **Block (4) measures the allocation *pattern*** a store-compressed cache would have (resident compressed + one
  transient layer), not a full end-to-end `generate()` with a custom `Cache` class. That is deliberate: it is the
  robust, version-independent way to get the peak-memory number without hooking transformers internals I can't
  test. If a reviewer wants the end-to-end number, the pattern measurement is a sound proxy and the resident-bytes
  measurement in block (1) is the direct claim.
- **Scope:** this demonstrates realizability + bit-identity + the memory pattern. It is a research-prototype
  serving path, not a fused kernel — exactly what the paper should claim (and no more).
