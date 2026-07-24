"""Single-model-load runner + PER-EXAMPLE score dump (for the powered VarRate-vs-KVzip paired bootstrap, #2 gold).
Identical to code/router_run.py EXCEPT: RUN_DUMP_PEX=1 writes the per-example score vector `pex` (already computed
for the CI, just never persisted) to pex_<tag>_<task>.json. Because every config reuses the same df0 ordering,
pex[i] is the SAME example i across configs -> VarRate and KVzip dumps are paired by index. A per-task fingerprint
(md5 of the gold answers, in order) is saved so pairing can be verified across the two presses.
  RUN_CONFIGS = comma list of: full | snapkv:KR | pca:KR | kvzip:KR | kvzippin:KR | varrate:KR | ...
  QUERY_AWARE = 1 (question in context) | 0 (compressed without question = prefix-reuse regime)
"""
import os, glob, json, sys, hashlib, torch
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
QUERY_AWARE = os.environ.get("QUERY_AWARE", "1") == "1"
DUMP_PEX = os.environ.get("RUN_DUMP_PEX", "0") == "1"                            # <-- only addition vs code/router_run.py
LOG_RANKS = os.environ.get("RUN_LOG_RANKS", "0") == "1"                          # opt-in: dump per-token rank/salience trace per (tag, task)
os.makedirs(OUTDIR, exist_ok=True)

print("loading pipeline (once)...", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs={}, trust_remote_code=True, device_map="auto")
pipe.model.eval(); print("pipeline loaded", flush=True)
print(f"attn_impl={getattr(pipe.model.config, '_attn_implementation', '?')} "
      f"| query_aware={QUERY_AWARE} | dump_pex={DUMP_PEX}", flush=True)
hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
# ISSUE #1 FIX -- pin the LongBench revision used by the main paper (Table 1/2). The old
# `sorted(...)[-1]` silently picked "the newest snapshot in whatever cache" and was the root
# cause of the qasper drift (KVzip-qasper 44.11 canonical vs 45.89 off-canonical). Override via
# LONGBENCH_REV only if you deliberately want a different snapshot.
LONGBENCH_REV = os.environ.get("LONGBENCH_REV", "2e9ade51ebf45d98942056c0716234f9d5d257d5")
snap = f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/{LONGBENCH_REV}"
assert os.path.isdir(snap), (
    f"canonical LongBench snapshot {LONGBENCH_REV} not found under {hub}. Download it with:\n"
    f"  huggingface-cli download Xnhyacinth/LongBench --repo-type dataset --revision {LONGBENCH_REV}")

def make_press(spec):
    p = spec.split(":"); name = p[0]
    if name == "full": return None, "full"
    if name == "snapkv":
        kr = float(p[1]); pr = SnapKVPress(); pr.compression_ratio = 1 - kr; return pr, f"snapkv_kr{int(kr*100)}"
    if name == "merging":
        kr = float(p[1]); pr = MergingPress(SnapKVPress()); pr.compression_ratio = 1 - kr; return pr, f"merging_kr{int(kr*100)}"
    if name == "pyramidkv":
        kr = float(p[1]); pr = PyramidKVPress(); pr.compression_ratio = 1 - kr; return pr, f"pyramidkv_kr{int(kr*100)}"
    if name == "adakv":
        kr = float(p[1]); pr = AdaKVPress(press=SnapKVPress()); pr.compression_ratio = 1 - kr; return pr, f"adakv_kr{int(kr*100)}"
    if name == "expectedattn":
        kr = float(p[1]); return ExpectedAttentionPress(compression_ratio=1 - kr), f"expectedattn_kr{int(kr*100)}"
    if name == "kvzippin":                                           # FAIR query-aware control: KVzip + SnapKV's pinned tail window
        from kvzip_pin_press import KVzipPinPress
        kr = float(p[1]); w = int(p[2]) if len(p) > 2 else 64
        return KVzipPinPress(compression_ratio=1 - kr, window=w), f"kvzippin_kr{int(kr*100)}"
    if name == "kvzip":                                             # KVzip (NeurIPS 2025 Oral): query-agnostic eviction by context reconstruction
        kr = float(p[1]); return KVzipPress(compression_ratio=1 - kr), f"kvzip_kr{int(kr*100)}"
    if name == "kivi":
        kb = int(p[1]); vb = int(p[2]) if len(p) > 2 else kb
        pr = KIVIPress(k_bits=kb, v_bits=vb); return pr, f"kivi_k{kb}v{vb}"
    if name == "pca":
        kr = float(p[1]); return PCAPress(PCA_BASES, target_kr=kr), f"pca_kr{int(kr*100)}"
    if name == "varrate":
        kr = float(p[1]); sig = p[2] if len(p) > 2 else "mass"; al = p[3] if len(p) > 3 else "waterfill"
        # GUARD (ctrl audit #5): VarRatePress silently maps unknown signals to "mass" (the real method) and
        # unknown allocs to "waterfill" -- a typo'd control/ablation would silently run the method under the
        # ablation's tag and be vacuous. Fail loudly instead; route ablation signals to their guarded subclass.
        assert sig in ("mass", "random", "fisher", "shuffle", "position"), f"unknown varrate signal {sig!r} in {spec!r}"
        assert al in ("waterfill", "fixed"), f"unknown varrate alloc {al!r} in {spec!r}"
        # Optional fields p[4:] -- rmin<N> (floor override) and s<N> (stride override), same grammar and tag
        # suffixes as the ablation branch src/router_run.py:52-57 so canonical reruns are tag-compatible with that
        # logs. GUARD (floor audit #3a): the old parser read only p[2]/p[3], so `...:rmin0` was silently
        # DROPPED and the default config ran under the DEFAULT tag (silent tag collision). Reject anything
        # unrecognized instead. (R<N> rank-cap grammar exists in that runner but VarRateRankPress is not
        # ported yet -- it fails loudly here until the rank-cap ablation is re-gated.)
        rmin, stride, R = 16, 16, None
        for x in p[4:]:
            if x.startswith("rmin") and x[4:].isdigit(): rmin = int(x[4:])
            elif x.startswith("s") and x[1:].isdigit():  stride = int(x[1:])
            elif x.startswith("R") and x[1:].isdigit():  R = int(x[1:])          # basis-rank cap ablation (audit R2a)
            else: raise AssertionError(f"unknown varrate field {x!r} in {spec!r} (supported: rmin<N>, s<N>, R<N>)")
        suff = "" if (sig == "mass" and al == "waterfill") else f"_{sig}_{al}"
        suff += "" if rmin == 16 else f"_rmin{rmin}"
        suff += "" if stride == 16 else f"_s{stride}"
        suff += "" if R is None else f"_R{R}"
        tag = f"varrate{suff}_kr{int(kr*100)}"
        if R is not None:                                           # rank-cap ablation lives in its own subclass (takes precedence)
            assert sig in ("mass", "random"), f"R-cap ablation supports mass/random only, got {sig!r} in {spec!r}"
            from varrate_rank_press import VarRateRankPress         # lazy: only rank-cap jobs need the module present
            return VarRateRankPress(PCA_BASES, target_kr=kr, signal=sig, alloc=al, rmin=rmin, stride=stride, maxrank=R), tag
        if sig in ("shuffle", "position"):                          # negative controls live in their own subclass
            from varrate_control_press import VarRateControlPress   # lazy: only control jobs need the module present
            return VarRateControlPress(PCA_BASES, target_kr=kr, signal=sig, alloc=al, rmin=rmin, stride=stride), tag
        if sig == "fisher":                                         # 2nd-order signal ablation lives in its own subclass
            from varrate_fisher_press import VarRateFisherPress     # lazy: only sigalloc jobs need the module present
            return VarRateFisherPress(PCA_BASES, target_kr=kr, signal=sig, alloc=al, rmin=rmin, stride=stride), tag
        if LOG_RANKS:                                               # floor-ablation evidence pipeline (rank/salience traces)
            from varrate_trace_press import VarRateTracePress       # lazy: only trace jobs need the module present
            return VarRateTracePress(PCA_BASES, target_kr=kr, signal=sig, alloc=al, rmin=rmin, stride=stride), tag
        return VarRatePress(PCA_BASES, target_kr=kr, signal=sig, alloc=al, rmin=rmin, stride=stride), tag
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
        df0["context"] = df0["context"] + df0["question"]; df0["question"] = ""
    fp = hashlib.md5(str(df0["answers"].tolist()).encode()).hexdigest()[:12]     # example-order fingerprint (same across configs)
    for spec in CONFIGS:
        press, tag = make_press(spec)
        df = df0.copy(); df["predicted_answer"] = None
        for context, g in df.groupby("context"):
            qs = g["question"].to_list(); mnt = int(g["max_new_tokens"].iloc[0]); ap = g["answer_prefix"].iloc[0]
            with torch.inference_mode():
                out = pipe(context, questions=qs, answer_prefix=ap, press=press, max_new_tokens=mnt, max_context_length=None)
            df.loc[g.index, "predicted_answer"] = out["answers"]
        score = calculate_metrics(df)
        mfn = dataset2metric[df["task"].iloc[0]]
        pex = [100.0 * max(mfn(str(df["predicted_answer"].iloc[i] or "").lstrip(), gt,
                               all_classes=df["all_classes"].iloc[i]) for gt in df["answers"].iloc[i])
               for i in range(len(df))]
        n = len(pex); sd = float(np.std(pex))
        results.setdefault(tag, {})[task] = {"mean": score, "n": n, "std": round(sd, 3),
                                             "ci95": round(1.96 * sd / max(1, n) ** 0.5, 3)}
        print(f"  [{tag}] {task} = {score} (n={n}, ±{1.96*sd/max(1,n)**0.5:.2f})", flush=True)
        json.dump(results, open(f"{OUTDIR}/results.json", "w"), indent=2)
        if DUMP_PEX:                                                             # persist the per-example vector for paired-over-examples bootstrap
            json.dump({"tag": tag, "task": task, "n": n, "mean": score, "fp": fp, "query_aware": QUERY_AWARE, "pex": pex},
                      open(f"{OUTDIR}/pex_{tag}_{task}.json", "w"))
        if LOG_RANKS and getattr(press, "_rank_log", None):                      # persist the per-token rank/salience trace (floor-ablation evidence)
            torch.save(press._rank_log, f"{OUTDIR}/rank_log_{tag}_{task}.pt"); press._rank_log = []
        torch.cuda.empty_cache()
print("RUN_DONE", flush=True)
