"""RULER task-diversity cross-check (tab:ruler / app:ruler) -- CANONICAL port of the ablation branch
src/router_run_longctx.py, fixing the RULER audit issues:

  RU1: RULER is PINNED (simonjegou/ruler @ RULER_REV, pre-fetched into the canonical cache) and loaded
       DIRECTLY from the hub snapshot parquet, offline. The datasets hub-name path (load_dataset with a
       repo id + data_dir) throws OfflineModeIsEnabled under HF_HUB_OFFLINE=1 even when cached -- the
       exact bug the NIAH runner hit -- so we glob the snapshot instead. NO network, NO fallback.
  RU2: the mirror hosts ONLY 4096/8192/16384 (verified via list_repo_files). The original listed
       16384,32768,65536,131072 and load_dataset(data_dir=...) was NOT wrapped, so under `set -e` the
       32768 iteration crashed the whole job. Here a ctxlen whose snapshot subdir is absent is SKIPPED
       with a clear message, never fatal; default RUN_CTXLENS=16384.
  RU3: report BOTH the micro per-example mean (what the original table used) AND RULER's official MACRO
       score (calculate_metrics, per-task then averaged over the 13 task families), plus the per-task
       breakdown. At n=40 across 13 tasks (~3/task) these differ; "RULER score" is now unambiguous.
  RU4/RU5: results.json is self-describing (_meta: model, revision, seed, regime, per-length task mix)
       and the per-task table is stored, so the number is regenerable and the n=40 noise is visible.
  RU6: answers are coerced to a list-of-strings defensively; regime + provenance printed.
  RU8: the MACRO metric reuses the canonical calculate_metrics (no hand-reimplementation drift); the
       per-example scorer is kept only for the micro CI and mirrors that helper's string_match logic.

  RUN_CTXLENS = comma list of RULER subsets (default "16384"; missing subsets skipped, not fatal)
  RUN_CONFIGS = full | snapkv:KR | varrate:KR   ;   RUN_N (fixed count, default 40) or RUN_FRACTION
"""
import os, glob, json, sys, torch
from datasets import load_dataset
from transformers import pipeline
from benchmarks.ruler.calculate_metrics import calculate_metrics, string_match_part, string_match_all
import numpy as np
from pca_press import PCAPress
from varrate_press import VarRatePress
from kvpress import SnapKVPress

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
assert os.path.isfile(PCA_BASES), f"canonical basis missing: {PCA_BASES}"
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/kvpress_results/longctx_canonical"
CTXLENS = [int(x) for x in os.environ.get("RUN_CTXLENS", "16384").split(",")]
CONFIGS = os.environ.get("RUN_CONFIGS", "full,snapkv:0.20,varrate:0.20").split(",")
FRACTION = float(os.environ.get("RUN_FRACTION", "1.0"))
RUN_N = os.environ.get("RUN_N", "40")
SEED = int(os.environ.get("RUN_SEED", "42"))
SKIP_FULL_AT = {int(x) for x in os.environ.get("RUN_SKIP_FULL_AT", "").split(",") if x}
RULER_REV = os.environ.get("RULER_REV", "24adceac8a0e6532936e8d721cd9e9084d2e4686")   # pinned snapshot
os.makedirs(OUTDIR, exist_ok=True)

HUB = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
SNAP = f"{HUB}/datasets--simonjegou--ruler/snapshots/{RULER_REV}"
if not os.path.isdir(SNAP):
    raise SystemExit(
        f"FATAL: pinned RULER snapshot {RULER_REV} not in the cache under {HUB}.\n"
        f"Pre-fetch it with:\n"
        f"  HF_HOME=/path/to/team_workdir/hf_cache huggingface-cli download simonjegou/ruler "
        f"--repo-type dataset --include '16384/*' --revision {RULER_REV}\n"
        f"(NO silent fallback / network: this is an offline, pinned load.)")


def make_press(spec):
    p = spec.split(":"); name = p[0]
    if name == "full": return None, "full"
    if name == "snapkv":
        kr = float(p[1]); pr = SnapKVPress(); pr.compression_ratio = 1 - kr; return pr, f"snapkv_kr{int(kr*100)}"
    if name == "varrate":
        kr = float(p[1]); return VarRatePress(PCA_BASES, target_kr=kr), f"varrate_kr{int(kr*100)}"
    raise ValueError(spec)


def per_example_micro(df):
    """Per-row string_match for the micro mean + its 95% CI (calculate_metrics only returns a per-task
    aggregate). RU8: REUSES the canonical string_match_part/all per row -- no hand-reimplementation, so
    it cannot drift from the official metric."""
    scores = []
    for _, row in df.iterrows():
        refs = [str(r) for r in list(row["answer"])]                              # RU6: coerce ndarray/list -> list[str]
        pred = str(row["predicted_answer"] or "").strip()
        if not refs: scores.append(0.0); continue
        fn = string_match_part if row["task"].split("_")[0] == "qa" else string_match_all
        scores.append(fn([pred], [refs]))                                         # single-example -> already 0..100
    return scores


print(f"loading pipeline (once)... | RULER@{RULER_REV[:8]} | basis={os.path.basename(PCA_BASES)}", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs={}, trust_remote_code=True, device_map="auto")
pipe.model.eval()
print(f"pipeline loaded | attn_impl={getattr(pipe.model.config,'_attn_implementation','?')} | query_aware=True "
      f"| n={RUN_N} | seed={SEED}", flush=True)

results = {"_meta": {"model": MODEL, "basis": PCA_BASES, "ruler_rev": RULER_REV, "query_aware": True,
                     "run_n": RUN_N, "seed": SEED, "configs": CONFIGS, "ctxlens": CTXLENS}}
for ctxlen in CTXLENS:
    files = glob.glob(f"{SNAP}/{ctxlen}/test-*.parquet")
    if not files:                                                                 # RU2: subset absent on the mirror -> skip, never crash
        print(f"=== ctx={ctxlen}: subset NOT in the pinned RULER mirror (only 4096/8192/16384 exist) -- SKIPPED ===", flush=True)
        continue
    print(f"=== loading RULER ctx={ctxlen} (offline, pinned) ===", flush=True)
    df0 = load_dataset("parquet", data_files=files, split="train").to_pandas()
    if RUN_N is not None: df0 = df0.sample(n=min(int(RUN_N), len(df0)), random_state=SEED).reset_index(drop=True)
    elif FRACTION < 1.0: df0 = df0.sample(frac=FRACTION, random_state=SEED).reset_index(drop=True)
    task_mix = df0["task"].value_counts().to_dict()                               # RU5: record the sampled task distribution
    results["_meta"].setdefault("task_mix", {})[str(ctxlen)] = {k: int(v) for k, v in task_mix.items()}
    print(f"  sampled n={len(df0)} across {len(task_mix)} tasks: {task_mix}", flush=True)
    df0["context"] = df0["context"] + df0["question"]; df0["question"] = ""        # query_aware transform (matches router_run.py)
    for spec in CONFIGS:
        if spec == "full" and ctxlen in SKIP_FULL_AT:
            print(f"  [full] ctx={ctxlen}: SKIPPED (memory-safety valve)", flush=True); continue
        press, tag = make_press(spec)
        df = df0.copy(); df["predicted_answer"] = None; n_oom = 0
        for context, g in df.groupby("context"):
            qs = g["question"].to_list(); mnt = int(g["max_new_tokens"].iloc[0]); ap = g["answer_prefix"].iloc[0]
            try:
                with torch.inference_mode():
                    out = pipe(context, questions=qs, answer_prefix=ap, press=press, max_new_tokens=mnt, max_context_length=None)
                df.loc[g.index, "predicted_answer"] = out["answers"]
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if not (isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()): raise
                n_oom += len(g); torch.cuda.empty_cache()
                print(f"  [{tag}] ctx={ctxlen}: OOM on one group ({len(g)} skipped)", flush=True)
        df_scored = df.dropna(subset=["predicted_answer"])
        if len(df_scored) == 0:
            print(f"  [{tag}] ctx={ctxlen}: ALL OOM, skipping ({n_oom})", flush=True); continue
        by_task = calculate_metrics(df_scored.copy())                             # RU8: canonical MACRO metric (per task)
        macro = round(float(np.mean([v["string_match"] for v in by_task.values()])), 2)   # RU3: official macro = mean over tasks
        pex = per_example_micro(df_scored)                                        # micro (what the original table reported)
        n = len(pex); sd = float(np.std(pex))
        micro = round(float(np.mean(pex)), 2); ci = round(1.96 * sd / max(1, n) ** 0.5, 2)
        results.setdefault(tag, {})[str(ctxlen)] = {"micro_mean": micro, "micro_ci95": ci, "macro_mean": macro,
                                                     "n": n, "n_oom": n_oom, "n_tasks": len(by_task),
                                                     "by_task": {k: v["string_match"] for k, v in by_task.items()}}
        print(f"  [{tag}] ctx={ctxlen}: micro={micro}±{ci} (n={n})  macro={macro} (over {len(by_task)} tasks)  n_oom={n_oom}", flush=True)
        json.dump(results, open(f"{OUTDIR}/results.json", "w"), indent=2)
        torch.cuda.empty_cache()
print("LONGCTX_RUN_DONE", flush=True)
