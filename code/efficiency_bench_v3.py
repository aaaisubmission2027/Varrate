"""efficiency_bench_v3 — same instrument as v2, extended to the two query-agnostic baselines (KVzip, Expected
Attention) so the COST comparison is ours and measured, not quoted from a docstring.

Footprint accounting differs per press family, because the presses store different things:
  full           : D * L * 2
  varrate / flat : 2*sum(r_t) [or 2*n_coded*r] + 2*n_ref*D + 2*n_coded*knn      (instrumented via press.fp)
  snapkv / expectedattn : ScorerPress -> physically prunes; measured from the RETURNED tensor shape
  kivi           : packed bits + group params + fp16 residual                    (instrumented via press.fp)
  kvzip          : does NOT call compress(); it sets module.masked_key_indices (head-wise "fake eviction",
                   neutralised at decode by attention_patch). We therefore MEASURE the number of masked
                   (layer, head, token) entries and charge only the survivors.

Note on fairness: kvpress reconstructs/masks rather than physically shrinking for varrate/flat/kivi/kvzip, so
peak_GB never reflects the saving (ThinKPress's own docstring notes the same: "we zero out the pruned dimensions
resulting in no memory gain"). kv_MB is the memory claim; peak_GB is reported only for transparency.
"""
import os, sys, time, glob, json, torch
import pandas as pd
from transformers import pipeline
from pca_press import PCAPress
from varrate_press import VarRatePress
from varrate_fast_press import VarRateFastPress
from kivi_press import KIVIPress
from kvpress import SnapKVPress, PyramidKVPress, AdaKVPress, ExpectedAttentionPress, KVzipPress

# Storage semantics differ per family -- getting these wrong silently yields kv_ratio=1.0 for the maskers.
MASKERS = {"kvzip", "adakv"}          # return keys/values UNCHANGED; set module.masked_key_indices (fake eviction)
PRUNERS = {"snapkv", "expectedattn", "pyramidkv"}   # physically gather() a subset of tokens (pyramidkv: per-layer budget)
CODECS  = {"varrate", "varrate_q4", "varrate_fast_fp32", "varrate_fast_bf16", "flat", "kivi2", "kivi4"}   # instrumented via press.fp

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
LENGTHS = [int(x) for x in os.environ.get("LENGTHS", "4096,8192,16384").split(",")]
GEN = int(os.environ.get("GEN", "64"))
KR = float(os.environ.get("KR", "0.20"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/kvpress_results/efficiency_v3"
os.makedirs(OUT, exist_ok=True)

print("loading pipeline...", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs={}, trust_remote_code=True, device_map="auto")
pipe.model.eval(); tok = pipe.tokenizer
cfg = pipe.model.config
NL, NKV = cfg.num_hidden_layers, getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
DH = cfg.hidden_size // cfg.num_attention_heads
D = 2 * NKV * DH
print(f"model: layers={NL} n_kv={NKV} d_h={DH} -> D={D} | attn={getattr(cfg,'_attn_implementation','?')}", flush=True)

hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
LONGBENCH_REV = os.environ.get("LONGBENCH_REV", "2e9ade51ebf45d98942056c0716234f9d5d257d5")   # pinned Table-1/2 snapshot (drift guard; SETUP_CANONICAL.md)
snap = f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/{LONGBENCH_REV}"
assert os.path.isdir(snap), f"canonical LongBench snapshot {LONGBENCH_REV} not found under {hub}"
df = pd.read_parquet(glob.glob(f"{snap}/gov_report/*.parquet")[0])
base_ids = tok("\n\n".join(df["context"].tolist()[:60]), return_tensors="pt").input_ids[0]


def make_press(name):
    if name == "full": return None
    if name == "varrate": return VarRatePress(PCA_BASES, target_kr=KR)
    if name == "varrate_q4": return VarRatePress(PCA_BASES, target_kr=KR, qbits=4)   # composability point (§10)
    if name == "varrate_fast_fp32": return VarRateFastPress(PCA_BASES, target_kr=KR, compute_dtype=torch.float32)
    if name == "varrate_fast_bf16": return VarRateFastPress(PCA_BASES, target_kr=KR, compute_dtype=torch.bfloat16)
    if name == "flat": return PCAPress(PCA_BASES, target_kr=KR)
    if name == "snapkv": p = SnapKVPress(); p.compression_ratio = 1 - KR; return p
    if name == "pyramidkv": p = PyramidKVPress(); p.compression_ratio = 1 - KR; return p
    if name == "adakv": p = AdaKVPress(press=SnapKVPress()); p.compression_ratio = 1 - KR; return p
    if name == "expectedattn": return ExpectedAttentionPress(compression_ratio=1 - KR)
    if name == "kvzip": return KVzipPress(compression_ratio=1 - KR)
    if name == "kivi2": return KIVIPress(k_bits=2, v_bits=2)
    if name == "kivi4": return KIVIPress(k_bits=4, v_bits=4)
    raise ValueError(name)


def clear_masks():                                       # kvzip/adakv leave module.masked_key_indices set
    for layer in pipe.model.model.layers:
        layer.self_attn.masked_key_indices = None


def count_masked():                                      # measured head-wise evictions left by KVzip
    n = 0
    for layer in pipe.model.model.layers:
        m = getattr(layer.self_attn, "masked_key_indices", None)
        if m is not None: n += int(m[0].numel())
    return n


def instrument(press):
    if press is None: return None, {}
    press.measure_fp = True; press.fp = {}
    shapes = {}
    orig = press.compress
    def wrapped(module, hidden_states, keys, values, attentions, kwargs):
        k, v = orig(module, hidden_states, keys, values, attentions, kwargs)
        shapes[module.layer_idx] = dict(L_in=int(keys.shape[2]), L_out=int(k.shape[2]),
                                        nkv=int(keys.shape[1]), dh=int(keys.shape[3]))
        return k, v
    try: press.compress = wrapped                        # KVzip never calls compress(); harmless there
    except Exception: pass
    return press, shapes


def kv_bytes(name, press, shapes, L, masked):
    full_layer = D * L * 2
    if name == "full": return float(NL * full_layer), 0
    if name in MASKERS:                                  # survivors of head-wise masking (kvzip, adakv)
        total_entries = NL * NKV * L
        kept = total_entries - masked
        return float(kept * 4 * DH), 0                   # per (layer,head,token): K+V = 2*d_h fp16 = 4*d_h bytes
    total, skipped = 0.0, 0
    for l in range(NL):
        f = press.fp.get(l) if press is not None else None
        if name in PRUNERS:
            s = shapes.get(l)
            if s is None: total += full_layer; skipped += 1; continue
            total += 2 * (2 * s["nkv"] * s["dh"]) * s["L_out"]
        elif name in ("varrate", "varrate_q4", "varrate_fast_fp32", "varrate_fast_bf16"):
            if f is None: total += full_layer; skipped += 1; continue
            qb = f["qbits"]                                   # coefficients: fp16, or qb bits + group min/scale
            cb = (2.0 * f["sum_r"] if qb >= 16                # fp16
                  else f["sum_r"] * (qb / 8.0 + 4.0 / 32.0))  # qb bits/coeff + 2 fp16 params per group of 32
            total += cb + 2 * f["nref"] * f["D"] + 2 * f["coded"] * f["knn"]
        elif name == "flat":
            if f is None: total += full_layer; skipped += 1; continue
            total += 2 * f["coded"] * f["r"] + 2 * f["nref"] * f["D"] + 2 * f["coded"] * f["knn"]
        elif name.startswith("kivi"):
            if f is None: total += full_layer; skipped += 1; continue
            nkv, dh, n, gs = f["nkv"], f["dh"], f["n_quant"], f["gs"]
            total += (nkv*dh*n*f["k_bits"]/8.0 + 4.0*nkv*dh*(n//gs)
                      + nkv*n*dh*f["v_bits"]/8.0 + 4.0*nkv*n*(dh//gs) + f["resid"]*f["D"]*2.0)
    return total, skipped


def timed(context, press, mnt):
    torch.cuda.synchronize(); t = time.time()
    with torch.inference_mode():
        pipe(context, questions=[""], answer_prefix="", press=press, max_new_tokens=mnt, max_context_length=None)
    torch.cuda.synchronize(); return time.time() - t


methods = ["full", "varrate", "varrate_fast_fp32", "varrate_fast_bf16", "varrate_q4", "flat",
           "snapkv", "pyramidkv", "adakv", "expectedattn", "kvzip", "kivi2", "kivi4"]
rows = []
print(f"\n{'ctx':>6s} {'method':13s} {'kv_MB':>9s} {'kv_ratio':>9s} {'prefill_s':>10s} {'pf_vs_full':>11s} "
      f"{'dec_tok/s':>10s} {'peak_GB':>8s}", flush=True)
for L in LENGTHS:
    context = tok.decode(base_ids[:L], skip_special_tokens=True)
    ntok = int(tok(context, return_tensors="pt").input_ids.numel())
    full_mb = NL * D * ntok * 2 / 1e6
    base_pf = None
    for name in methods:
        try:
            clear_masks()
            press, shapes = instrument(make_press(name))
            timed(context, press, 4)
            clear_masks()
            torch.cuda.reset_peak_memory_stats()
            t1 = timed(context, press, 1)                 # prefill (+1 tok)
            masked = count_masked()                       # measured right after a compressing pass
            tN = timed(context, press, GEN)
            peak = torch.cuda.max_memory_allocated() / 1e9
            kvb, skipped = kv_bytes(name, press, shapes, ntok, masked)
            if name == "full": base_pf = t1
            kv_mb = kvb / 1e6
            row = dict(L=ntok, method=name, kv_MB=round(kv_mb, 1), kv_ratio=round(kv_mb/full_mb, 4),
                       prefill_s=round(t1, 3), pf_overhead_pct=(None if base_pf in (None, 0) else round(100*(t1/base_pf-1), 1)),
                       decode_tok_s=round((GEN-1)/max(1e-6, tN-t1), 1), peak_GB=round(peak, 2),
                       masked_entries=masked, layers_skipped=skipped, full_kv_MB=round(full_mb, 1))
            rows.append(row)
            ov = "  base" if row["pf_overhead_pct"] is None else f"{row['pf_overhead_pct']:+.1f}%"
            print(f"{ntok:>6d} {name:13s} {kv_mb:>9.1f} {kv_mb/full_mb:>9.4f} {t1:>10.3f} {ov:>11s} "
                  f"{row['decode_tok_s']:>10.1f} {peak:>8.2f}", flush=True)
            json.dump(rows, open(f"{OUT}/results.json", "w"), indent=2)
        except Exception as e:
            print(f"{ntok:>6d} {name:13s}  FAILED: {type(e).__name__}: {str(e)[:90]}", flush=True)
        finally:
            clear_masks()
            try: del press
            except Exception: pass
            torch.cuda.empty_cache()
print("\nEFFICIENCY_V3_DONE", flush=True)
