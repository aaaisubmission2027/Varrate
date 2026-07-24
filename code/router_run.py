"""Single-model-load runner: loads the kv-press pipeline ONCE, then runs many (config, task) combos through the
SAME pipeline + calculate_metrics (parity with evaluate.py: same query_aware transform, same groupby-context
inference, same scorer). Removes the per-eval model-reload tax. Configs/tasks/fraction via env.
  RUN_CONFIGS = comma list of: full | snapkv:KR | pca:KR | router:KR:FRAC[:inv]
  RUN_TASKS   = space list of LongBench tasks ; RUN_FRACTION (default 1.0) ; arg1 = output dir."""
import os, glob, json, sys, torch
from datasets import load_dataset
from transformers import pipeline
from benchmarks.longbench.calculate_metrics import calculate_metrics, dataset2metric
import numpy as np
from pca_press import PCAPress
from router_press import RouterPress
from varrate_press import VarRatePress
from varrate_fast_press import VarRateFastPress
from kivi_press import KIVIPress
from kvpress import SnapKVPress, MergingPress, PyramidKVPress, AdaKVPress, ExpectedAttentionPress, KVzipPress

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt"); RT_BASES = "/path/to/team_workdir/router_bases_llama31.pt"
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/kvpress_results/router_run"
TASKS = os.environ.get("RUN_TASKS", "gov_report trec").split()
CONFIGS = os.environ.get("RUN_CONFIGS", "full,snapkv:0.45,pca:0.45,router:0.45:0.5").split(",")
FRACTION = float(os.environ.get("RUN_FRACTION", "1.0"))
# QUERY_AWARE=1 (default, all prior runs): question is appended to the context, so the press's observation window
# SEES the question -> query-conditioned compression. QUERY_AWARE=0: the context is compressed WITHOUT the question
# (prefix-cache / multi-query reuse). Selection then evicts on a query-agnostic signal and cannot recover; a codec
# only lowers rank. groupby(context) then answers ALL questions of a document against ONE compressed cache.
QUERY_AWARE = os.environ.get("QUERY_AWARE", "1") == "1"
os.makedirs(OUTDIR, exist_ok=True)

print("loading pipeline (once)...", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs={}, trust_remote_code=True, device_map="auto")
pipe.model.eval(); print("pipeline loaded", flush=True)
print(f"attn_impl={getattr(pipe.model.config, '_attn_implementation', '?')} "                   # KVzipPress asserts != 'eager'
      f"| query_aware={QUERY_AWARE}", flush=True)
hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
LONGBENCH_REV = os.environ.get("LONGBENCH_REV", "2e9ade51ebf45d98942056c0716234f9d5d257d5")   # pinned Table-1/2 snapshot (drift guard; SETUP_CANONICAL.md)
snap = f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/{LONGBENCH_REV}"
assert os.path.isdir(snap), f"canonical LongBench snapshot {LONGBENCH_REV} not found under {hub}"

def make_press(spec):
    p = spec.split(":"); name = p[0]
    if name == "full": return None, "full"
    if name == "snapkv":
        kr = float(p[1]); pr = SnapKVPress(); pr.compression_ratio = 1 - kr; return pr, f"snapkv_kr{int(kr*100)}"
    if name == "merging":                                            # SnapKV select, but MERGE evicted values into survivors
        kr = float(p[1]); pr = MergingPress(SnapKVPress()); pr.compression_ratio = 1 - kr; return pr, f"merging_kr{int(kr*100)}"
    if name == "pyramidkv":                                          # PyramidKV: layer-wise pyramid budget on SnapKV scoring (NeurIPS-family baseline)
        kr = float(p[1]); pr = PyramidKVPress(); pr.compression_ratio = 1 - kr; return pr, f"pyramidkv_kr{int(kr*100)}"
    if name == "adakv":                                              # Ada-KV: head-wise adaptive budget wrapping SnapKV (NeurIPS 2025)
        kr = float(p[1]); pr = AdaKVPress(press=SnapKVPress()); pr.compression_ratio = 1 - kr; return pr, f"adakv_kr{int(kr*100)}"
    if name == "expectedattn":                                       # Expected Attention (arXiv 2510.00636): QUERY-AGNOSTIC, closed-form future-query attention
        kr = float(p[1]); return ExpectedAttentionPress(compression_ratio=1 - kr), f"expectedattn_kr{int(kr*100)}"
    if name == "kvzippin":                                           # FAIR query-aware control: KVzip + SnapKV's pinned tail window (see kvzip_pin_press.py)
        from kvzip_pin_press import KVzipPinPress
        kr = float(p[1]); w = int(p[2]) if len(p) > 2 else 64
        return KVzipPinPress(compression_ratio=1 - kr, window=w), f"kvzippin_kr{int(kr*100)}"

    if name == "kvzip":                                              # KVzip (NeurIPS 2025 Oral): QUERY-AGNOSTIC eviction scored by context reconstruction
        kr = float(p[1]); return KVzipPress(compression_ratio=1 - kr), f"kvzip_kr{int(kr*100)}"
    if name == "kivi":                                               # KIVI-style quant (per-channel keys, per-token values); k[:v] bits
        kb = int(p[1]); vb = int(p[2]) if len(p) > 2 else kb
        pr = KIVIPress(k_bits=kb, v_bits=vb); return pr, f"kivi_k{kb}v{vb}"
    if name == "pca":
        kr = float(p[1]); return PCAPress(PCA_BASES, target_kr=kr), f"pca_kr{int(kr*100)}"
    if name == "varrate":
        kr = float(p[1]); sig = p[2] if len(p) > 2 else "mass"; al = p[3] if len(p) > 3 else "waterfill"
        suff = "" if (sig == "mass" and al == "waterfill") else f"_{sig}_{al}"
        return VarRatePress(PCA_BASES, target_kr=kr, signal=sig, alloc=al), f"varrate{suff}_kr{int(kr*100)}"
    if name == "varratestride":                                      # stride ablation: is the exact-reference budget the binding constraint?
        kr = float(p[1]); st = int(p[2])
        return VarRatePress(PCA_BASES, target_kr=kr, stride=st), f"varrate_s{st}_kr{int(kr*100)}"
    if name == "varratefast":                                        # optimized impl of the SAME algorithm (supplementary)
        kr = float(p[1]); dt = p[2] if len(p) > 2 else "bf16"
        import torch as _t
        return (VarRateFastPress(PCA_BASES, target_kr=kr, compute_dtype=(_t.float32 if dt == "fp32" else _t.bfloat16)),
                f"varratefast_{dt}_kr{int(kr*100)}")
    if name == "varrateq":                                           # VarRate composed with coefficient quantization (varrateq:KR:BITS)
        kr = float(p[1]); qb = int(p[2]) if len(p) > 2 else 4
        return VarRatePress(PCA_BASES, target_kr=kr, qbits=qb), f"varrate_q{qb}_kr{int(kr*100)}"
    if name == "router":
        kr = float(p[1]); fr = float(p[2]); inv = len(p) > 3 and p[3] == "inv"
        pr = RouterPress(RT_BASES); pr.target_kr = kr; pr.diffuse_frac = fr; pr.invert = inv; pr.compression_ratio = 1 - kr
        return pr, f"router_kr{int(kr*100)}_f{int(fr*100)}{'_inv' if inv else ''}"
    raise ValueError(spec)

results = {}
for task in TASKS:
    df0 = load_dataset("parquet", data_files=glob.glob(f"{snap}/{task}/*.parquet"), split="train").to_pandas()
    if FRACTION < 1.0: df0 = df0.sample(frac=FRACTION, random_state=42).reset_index(drop=True)
    if QUERY_AWARE:
        df0["context"] = df0["context"] + df0["question"]; df0["question"] = ""    # query_aware transform (default)
    for spec in CONFIGS:
        press, tag = make_press(spec)
        df = df0.copy(); df["predicted_answer"] = None
        for context, g in df.groupby("context"):
            qs = g["question"].to_list(); mnt = int(g["max_new_tokens"].iloc[0]); ap = g["answer_prefix"].iloc[0]
            with torch.inference_mode():
                out = pipe(context, questions=qs, answer_prefix=ap, press=press, max_new_tokens=mnt, max_context_length=None)
            df.loc[g.index, "predicted_answer"] = out["answers"]
        score = calculate_metrics(df)
        mfn = dataset2metric[df["task"].iloc[0]]                                    # per-example metric for CIs
        pex = [100.0 * max(mfn(str(df["predicted_answer"].iloc[i] or "").lstrip(), gt,
                               all_classes=df["all_classes"].iloc[i]) for gt in df["answers"].iloc[i])
               for i in range(len(df))]
        n = len(pex); sd = float(np.std(pex))
        results.setdefault(tag, {})[task] = {"mean": score, "n": n, "std": round(sd, 3),
                                             "ci95": round(1.96 * sd / max(1, n) ** 0.5, 3)}
        print(f"  [{tag}] {task} = {score} (n={n}, ±{1.96*sd/max(1,n)**0.5:.2f})", flush=True)
        json.dump(results, open(f"{OUTDIR}/results.json", "w"), indent=2)
        torch.cuda.empty_cache()
print("RUN_DONE", flush=True)
