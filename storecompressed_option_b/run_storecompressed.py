"""
run_storecompressed.py -- OPTION B measurement driver.

Prefills ONE long-context prompt through VarRateStorePress and reports the four numbers that answer
reviewer weakness #1 (no realized runtime memory win):

  (1) MEASURED RESIDENT FOOTPRINT : store-compressed KV payload vs reconstruct-in-place payload, summed over
                                    layers -> "the ~20% is real, held on the GPU, not analytical".
  (2) BIT-IDENTITY                : max|delta| between store-reconstructed kh,vh and reconstruct-in-place
                                    kh,vh. If 0, the accuracy tables transfer, NO rerun.
  (3) RECONSTRUCTION LATENCY      : time to reconstruct all layers once (added per-decode-step cost), basis
                                    GPU-resident (no re-upload).
  (4) PEAK GPU MEMORY (sim decode): torch.cuda.max_memory_allocated for the store-compressed pattern
                                    (compressed reps resident + one layer reconstructed transiently) vs the
                                    reconstruct-in-place pattern (full cache resident). Model-only baseline is
                                    subtracted so the KV-region delta is isolated.

RUN (single GPU for a clean memory number) -- see run_storecompressed.sh. Env vars:
  MODEL_NAME (Llama-3.1-8B-Instruct), PCA_BASES (/path/to/team_workdir/pca_bases_llama31.pt), CTX (16384),
  KR (0.20), STORE_DTYPE (fp16|fp32), CROSS_CHECK (0|1), SIM_DECODE_STEPS (8), ATTN (sdpa).

This file lives OUTSIDE the paper codebase and imports the codec read-only.
"""
import os
import sys
import gc
import glob
import time
import torch

# --- paper codec + vendored kvpress on the path (read-only) ---
for _p in ("/path/to/team_workdir/KV_compression/src",        # varrate_press.py, pca_press.py
           "/path/to/team_workdir/KV_compression/code",       # fast/kivi presses if ever needed
           "/path/to/team_workdir/baselines/kvpress"):        # vendored kvpress, so `import kvpress` resolves
    if _p not in sys.path:
        sys.path.insert(0, _p)

from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from varrate_store_press import VarRateStorePress, _bytes

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
CTX = int(os.environ.get("CTX", "16384"))
KR = float(os.environ.get("KR", "0.20"))
STORE_DTYPE = {"fp16": torch.float16, "fp32": torch.float32}[os.environ.get("STORE_DTYPE", "fp16")]
CROSS = os.environ.get("CROSS_CHECK", "0") == "1"
STEPS = int(os.environ.get("SIM_DECODE_STEPS", "8"))
ATTN = os.environ.get("ATTN", "sdpa")                 # sdpa avoids materializing [L,L] at 16K (eager OOMs)
dev = "cuda:0"


def gb(x):
    return x / 1e9


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_context(tok):
    """A real ~CTX-token context: LongBench gov_report if available, else a long synthetic passage."""
    try:
        import pandas as pd
        hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
        snap = sorted(glob.glob(f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/*"))[-1]
        df = pd.read_parquet(glob.glob(f"{snap}/gov_report/*.parquet")[0])
        text = "\n\n".join(df["context"].tolist()[:60])
    except Exception as e:
        print(f"[warn] LongBench gov_report not found ({e}); using a synthetic long passage.", flush=True)
        text = ("The key-value cache is the main memory bottleneck in long-context inference. " * 4000)
    ids = tok(text, return_tensors="pt").input_ids[0][:CTX]
    return ids.unsqueeze(0)


def dummy_read(kh, vh):
    """A minimal decode-step read of a layer's cache (one query attends over L keys, then reads values)."""
    q = torch.randn(1, kh.shape[1], 1, kh.shape[-1], device=kh.device, dtype=kh.dtype)
    attn = torch.matmul(q, kh.transpose(-1, -2))                 # [1, nkv, 1, L]
    out = torch.matmul(attn.to(vh.dtype), vh)                    # [1, nkv, 1, dh]
    return out.sum()


def main():
    print(f"model={MODEL}\nbasis={PCA_BASES}\nctx={CTX} KR={KR} store_dtype={STORE_DTYPE} "
          f"cross_check={CROSS} attn={ATTN}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                 attn_implementation=ATTN).to(dev).eval()
    input_ids = load_context(tok).to(dev)
    print(f"prefill tokens: {input_ids.shape[1]}", flush=True)

    press = VarRateStorePress(PCA_BASES, target_kr=KR, store_dtype=STORE_DTYPE,
                              cross_check=CROSS, keep_store=True)

    # ---- prefill with compression applied (canonical KVPress usage) ----
    cache = DynamicCache()
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        with press(model):
            model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    prefill_peak = torch.cuda.max_memory_allocated()

    layers = sorted(press.fp.keys())
    assert layers, "compress() never ran -- check L>=128, basis has these layers, and the press hook attached."

    # ================= (1) MEASURED RESIDENT FOOTPRINT (payload bytes) =================
    comp = sum(press.fp[l]["paper_bytes"] for l in layers)
    comp_side = sum(press.fp[l]["side_bytes"] for l in layers)
    full = sum(press.fp[l]["full_bytes"] for l in layers)
    print("\n================ (1) MEASURED RESIDENT KV FOOTPRINT (payload) ================")
    print(f"  reconstruct-in-place (full kh,vh, all layers): {gb(full):.3f} GB")
    print(f"  store-compressed  (paper 3 terms, all layers): {gb(comp):.3f} GB   ({100*comp/full:.2f}% of full)")
    print(f"  store-compressed  + integer side-info        : {gb(comp+comp_side):.3f} GB   "
          f"({100*(comp+comp_side)/full:.2f}% of full)")
    print(f"  ==> resident KV payload reduction: {full/max(1,comp):.2f}x (paper terms), "
          f"{full/max(1,comp+comp_side):.2f}x (incl. side-info)")

    # ================= (2) BIT-IDENTITY =================
    dk = max(press.delta[l][0] for l in layers)
    dv = max(press.delta[l][1] for l in layers)
    print("\n================ (2) BIT-IDENTITY (store-reconstruct vs reconstruct-in-place) ================")
    print(f"  store_dtype={STORE_DTYPE}   max|delta| keys={dk:.3e}   vals={dv:.3e}")
    if dk == 0.0 and dv == 0.0:
        print("  ==> BIT-IDENTICAL. Accuracy of Tables 1-3 transfers unchanged, NO rerun.")
    else:
        print("  ==> NOT bit-identical (fp16 store rounding). Options: (a) STORE_DTYPE=fp32 for exact identity")
        print(f"      at a larger footprint, or (b) rerun the 3-task accuracy in this mode and report within-noise")
        print(f"      (bf16 precedent: max|delta|=0.07). Current max|delta|={max(dk,dv):.3e}.")

    # ================= (3) RECONSTRUCTION LATENCY (basis GPU-resident) =================
    for l in layers:                                            # warm up + populate the GPU basis cache
        press._vh(l, dev)
    for l in layers[:2]:
        press.reconstruct_layer(l)
    sync()
    t0 = time.perf_counter()
    for _ in range(STEPS):
        for l in layers:
            kh, vh = press.reconstruct_layer(l)
            del kh, vh
    sync()
    per_step_ms = 1000 * (time.perf_counter() - t0) / STEPS
    print("\n================ (3) RECONSTRUCTION LATENCY (added per decode step) ================")
    print(f"  reconstruct ALL {len(layers)} layers once: {per_step_ms:.2f} ms   "
          f"({per_step_ms/len(layers):.3f} ms/layer)")

    # ================= (4) PEAK GPU MEMORY over a simulated decode step =================
    # basis is model-side (GPU-resident once); measure it so it can be reported separately, per the paper's
    # convention that the basis is not charged to the per-sequence cache.
    basis_bytes = sum(t.element_size() * t.nelement() for t in press._gpu_bases.values())

    # (a) STORE-COMPRESSED pattern: free the full prefill cache; keep only the compressed reps; reconstruct
    #     one layer at a time, transiently, exactly as a store-compressed decode would.
    del cache
    gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_store = torch.cuda.memory_allocated()                  # model + compressed store + basis
    with torch.no_grad():
        for l in layers:
            kh, vh = press.reconstruct_layer(l)
            _ = dummy_read(kh, vh)
            del kh, vh
    peak_store = torch.cuda.max_memory_allocated()

    # (b) build the reconstruct-in-place resident set (full cache) from the store, THEN drop the store + basis
    #     (reconstruct-in-place needs neither at decode) so the two modes are compared fairly.
    full_cache = {l: press.reconstruct_layer(l) for l in layers}
    press.store.clear()
    press.free_gpu_bases()
    gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_inplace = torch.cuda.memory_allocated()                # model + full cache
    with torch.no_grad():
        for l in layers:
            kh, vh = full_cache[l]
            _ = dummy_read(kh, vh)
    peak_inplace = torch.cuda.max_memory_allocated()

    # (c) model-only baseline
    del full_cache
    gc.collect(); torch.cuda.empty_cache()
    model_only = torch.cuda.memory_allocated()

    store_resident_kv = base_store - model_only - basis_bytes   # compressed reps only
    inplace_resident_kv = base_inplace - model_only             # full cache only
    print("\n================ (4) PEAK GPU MEMORY over a simulated decode step ================")
    print(f"  model-only baseline (weights)              : {gb(model_only):.3f} GB")
    print(f"  basis (model-side, GPU-resident once)      : {gb(basis_bytes):.3f} GB   [not charged to KV, per paper]")
    print(f"  --- resident KV region (measured, minus model & basis) ---")
    print(f"    reconstruct-in-place (full cache)        : {gb(inplace_resident_kv):.3f} GB")
    print(f"    store-compressed     (compressed reps)   : {gb(store_resident_kv):.3f} GB")
    print(f"    ==> resident KV reduction                : {inplace_resident_kv/max(1,store_resident_kv):.2f}x")
    print(f"  --- peak allocated over the decode step (incl. transient reconstruction) ---")
    print(f"    reconstruct-in-place                     : {gb(peak_inplace):.3f} GB  "
          f"(KV+transient: {gb(peak_inplace-model_only):.3f} GB)")
    print(f"    store-compressed                         : {gb(peak_store):.3f} GB  "
          f"(KV+basis+transient: {gb(peak_store-model_only):.3f} GB)")
    print(f"    ==> peak reduction over the decode step  : "
          f"{(peak_inplace-model_only)/max(1,(peak_store-model_only)):.2f}x")
    print(f"\n  (prefill peak was {gb(prefill_peak):.3f} GB; note our INSTRUMENTED prefill holds BOTH the full cache "
          f"and the compressed reps at once, so it over-counts a real deployment -- the decode numbers above are the claim.)")

    print("\nDONE. For the paper (§4.4): report (1) resident footprint ratio + (2) bit-identity + (3) latency; "
          "(4) is the headline peak-memory drop. Run STORE_DTYPE=fp16 (footprint) AND fp32 (exact identity) and "
          "use (2) to decide the accuracy story.")


if __name__ == "__main__":
    main()
