"""
run_fp16_accuracy.py -- measure the ACCURACY of the store-compressed fp16 mode (the realized 20% footprint),
and compare it to the paper's fp32 reconstruct-in-place VarRate on the SAME examples.

It replicates router_run.py's eval loop EXACTLY (same query_aware transform, same groupby-context inference,
same calculate_metrics + per-example CI), swapping only the press. Two configs, run back to back:
  varrate_fp32_inplace : the paper's VarRatePress (reconstruct-in-place)  -> reproduces the Table-1 number
  varrate_fp16_store   : VarRateFp16StorePress (fp16 coefficients + fp16 exact tokens) -> the realized 20% mode

If the deltas are within the per-task CI, the 20% store-compressed footprint is validated at the reported
accuracy, and §4.4 can claim "5.6x realized reduction, accuracy unchanged (measured)".

RUN from the eval dir (the .sh does `cd`), so benchmarks/varrate_press/pca_press resolve to the paper's copies.
"""
import os, glob, json, sys
import numpy as np
import torch

EVAL_DIR = "/path/to/team_workdir/baselines/kvpress/evaluation"
sys.path.insert(0, EVAL_DIR)                                   # varrate_press, pca_press, benchmarks (the paper's)
sys.path.insert(0, "/path/to/team_workdir/storecompressed_option_b") # my fp16 press (distinct filename, no conflict)

import kvpress  # noqa: F401  -- registers the "kv-press-text-generation" pipeline task
from datasets import load_dataset
from transformers import pipeline
from benchmarks.longbench.calculate_metrics import calculate_metrics, dataset2metric
from varrate_press import VarRatePress
from varrate_fp16store_press import VarRateFp16StorePress

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/storecompressed_option_b/fp16_acc"
TASKS = os.environ.get("RUN_TASKS", "passage_retrieval_en musique gov_report").split()
KR = float(os.environ.get("KR", "0.20"))
FRACTION = float(os.environ.get("RUN_FRACTION", "1.0"))
QUERY_AWARE = os.environ.get("QUERY_AWARE", "1") == "1"       # 1 = the setting used for Table 1 / composability
CONFIG = os.environ.get("CONFIG", "both")                     # fp32 | fp16 | both  (split across jobs to parallelize)
RUN_TAG = os.environ.get("RUN_TAG", "results")               # unique per job so parallel jobs don't clobber the json
os.makedirs(OUTDIR, exist_ok=True)

print(f"model={MODEL}\nbasis={PCA_BASES}\ntasks={TASKS} KR={KR} query_aware={QUERY_AWARE} frac={FRACTION}", flush=True)
print("loading pipeline (once)...", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs={}, trust_remote_code=True, device_map="auto")
pipe.model.eval()
print(f"attn_impl={getattr(pipe.model.config, '_attn_implementation', '?')}", flush=True)
hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
snap = sorted(glob.glob(f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/*"))[-1]

_ALL = {
    "fp32": ("varrate_fp32_inplace", lambda: VarRatePress(PCA_BASES, target_kr=KR)),           # paper's reconstruct-in-place
    "fp16": ("varrate_fp16_store",   lambda: VarRateFp16StorePress(PCA_BASES, target_kr=KR)),  # realized 20% store-compressed
}
_keys = ["fp32", "fp16"] if CONFIG == "both" else [CONFIG]
CONFIGS = [(_ALL[k][0], _ALL[k][1]()) for k in _keys]
print(f"config(s): {[t for t, _ in CONFIGS]}  run_tag={RUN_TAG}", flush=True)

results = {}
for task in TASKS:
    df0 = load_dataset("parquet", data_files=glob.glob(f"{snap}/{task}/*.parquet"), split="train").to_pandas()
    if FRACTION < 1.0:
        df0 = df0.sample(frac=FRACTION, random_state=42).reset_index(drop=True)
    if QUERY_AWARE:
        df0["context"] = df0["context"] + df0["question"]; df0["question"] = ""     # query_aware transform (default)
    for tag, press in CONFIGS:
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
        print(f"  [{tag}] {task} = {score} (n={n}, +/-{1.96*sd/max(1,n)**0.5:.2f})", flush=True)
        json.dump(results, open(f"{OUTDIR}/{RUN_TAG}.json", "w"), indent=2)
        torch.cuda.empty_cache()

# ---- paired delta summary (only when both configs ran in this job) ----
if "varrate_fp32_inplace" in results and "varrate_fp16_store" in results:
    print("\n==== fp16-store vs fp32-inplace (accuracy delta, same examples) ====", flush=True)
    for task in TASKS:
        a = results["varrate_fp32_inplace"][task]["mean"]
        b = results["varrate_fp16_store"][task]["mean"]
        ci = results["varrate_fp32_inplace"][task]["ci95"]
        print(f"  {task}: fp32_inplace={a}  fp16_store={b}  delta={b-a:+.3f}  (CI +/-{ci}) -> "
              f"{'within noise' if abs(b-a) <= ci else 'OUTSIDE CI -- CHECK'}", flush=True)
print("FP16_ACC_DONE", flush=True)
