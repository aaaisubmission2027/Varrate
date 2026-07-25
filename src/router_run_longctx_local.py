"""RULER long-context eval on LOCALLY generated data (review follow-up F4) -- canonical port of
the ablation branch src/router_run_longctx_local.py.

Why local data: the simonjegou/ruler HF mirror hosts only 4096/8192/16384 (verified via
list_repo_files), which is why App. app:ruler's 32K-128K plan was dropped. RULER's own generator
spans 4K-128K, so scripts/setup_ruler_local_canonical.sh regenerates the missing lengths.

Why not kvpress's vendored get_dataframe(): it regex-splits RULER's `input` on an answer-prefix
boilerplate the current template no longer embeds there, so it raises AttributeError on current data.
That part of that diagnosis was right.

WHAT CHANGED (audit F4-4): that loader concluded from that failure that there is no answer prefix and
hardcoded answer_prefix="". Current RULER in fact emits it as its OWN FIELD, non-empty, e.g.
    answer_prefix = " The special magic number for smoggy-caliber mentioned in the provided text is"
Discarding it changes the prompt for EVERY method (the model is no longer primed to answer), and it
would also make these cells non-comparable with the paper's existing 16K RULER row, which came from
the mirror path where the prefix was present. This loader uses the field RULER provides.

Also recorded: `token_position_answer`, RULER's exact needle token position, kept per row so a
needle-level analysis needs no reverse-engineering.

  RULER_DATA_DIR = dir containing <ctxlen>/<task>/*.jsonl (setup script's output)
  RUN_CTXLENS = comma list ; RUN_CONFIGS = full | snapkv:KR | varrate:KR | pca:KR
  RUN_N (per-task cap, applied PER TASK so the task mix stays balanced) ; RUN_SKIP_FULL_AT
  NIAH_MAXMEM = per-GPU GiB caps, e.g. "10,10" -> shard the model (needed for full @128K)
"""
import glob, json, os, re, sys, torch
import numpy as np
import pandas as pd
from transformers import pipeline
from benchmarks.ruler.calculate_metrics import calculate_metrics, string_match_part, string_match_all
from pca_press import PCAPress
from varrate_press import VarRatePress
from kvpress import SnapKVPress

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
assert os.path.isfile(PCA_BASES), f"canonical basis missing: {PCA_BASES}"
RULER_DATA_DIR = os.environ["RULER_DATA_DIR"]                                    # required: no silent fallback
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/kvpress_results/ruler_local"
CTXLENS = [int(x) for x in os.environ.get("RUN_CTXLENS", "32768,65536,131072").split(",")]
CONFIGS = os.environ.get("RUN_CONFIGS", "full,snapkv:0.20,varrate:0.20").split(",")
RUN_N = int(os.environ.get("RUN_N", "10"))                                       # PER TASK (audit F4-8)
SEED = int(os.environ.get("RUN_SEED", "42"))
SKIP_FULL_AT = {int(x) for x in os.environ.get("RUN_SKIP_FULL_AT", "").split(",") if x}
os.makedirs(OUTDIR, exist_ok=True)


def load_local_ruler(path, n_per_task, seed):
    """Read RULER's own jsonl (input / outputs / answer_prefix), sampling n PER TASK so the task mix
    is balanced rather than whatever a pooled random draw happens to give (audit F4-8)."""
    assert re.match(r".*/\d+$", str(path)), "path should end with the context length"
    rows = []
    for task_path in sorted(glob.glob(os.path.join(path, "*", "*.jsonl"))):
        task = os.path.basename(os.path.dirname(task_path))
        recs = [json.loads(l) for l in open(task_path)]
        if n_per_task and len(recs) > n_per_task:
            recs = pd.Series(recs).sample(n=n_per_task, random_state=seed).tolist()
        for r in recs:
            rows.append({"context": r["input"], "question": "",
                         "answer_prefix": r.get("answer_prefix", ""),   # F4-4: USE what RULER provides
                         "answer": r["outputs"], "task": task,
                         "needle_token_pos": r.get("token_position_answer"),
                         "ruler_len": r.get("length"),
                         "max_new_tokens": {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}
                                            .get(task.split("_")[0], 128)})
    assert rows, f"no *.jsonl under {path}/<task>/ -- run setup_ruler_local_canonical.sh first"
    return pd.DataFrame(rows)


def make_press(spec):
    p = spec.split(":"); name = p[0]
    if name == "full": return None, "full"
    if name == "snapkv":
        kr = float(p[1]); pr = SnapKVPress(); pr.compression_ratio = 1 - kr; return pr, f"snapkv_kr{int(kr*100)}"
    if name == "pca":
        kr = float(p[1]); return PCAPress(PCA_BASES, target_kr=kr), f"pca_kr{int(kr*100)}"
    if name == "varrate":
        kr = float(p[1]); return VarRatePress(PCA_BASES, target_kr=kr), f"varrate_kr{int(kr*100)}"
    raise ValueError(spec)


def per_example_scores(df):
    """Per-row string_match, REUSING the canonical helpers so it cannot drift from calculate_metrics."""
    out = []
    for _, row in df.iterrows():
        refs = [str(x) for x in list(row["answer"])]
        pred = str(row["predicted_answer"] or "").strip()
        if not refs: out.append(0.0); continue
        fn = string_match_part if row["task"].split("_")[0] == "qa" else string_match_all
        out.append(fn([pred], [refs]))
    return out


_mk = {}
MAXMEM = os.environ.get("NIAH_MAXMEM", "")
if MAXMEM:                                                                       # audit F4-2: shard so full@128K can run
    _mk["max_memory"] = {i: f"{c.strip()}GiB" for i, c in enumerate(MAXMEM.split(","))}
    print(f"forcing model shard with max_memory={_mk['max_memory']}", flush=True)
print("loading pipeline (once)...", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs=_mk, trust_remote_code=True, device_map="auto")
pipe.model.eval()
print(f"pipeline loaded | attn_impl={getattr(pipe.model.config,'_attn_implementation','?')} "
      f"| n_per_task={RUN_N} | seed={SEED} | data={RULER_DATA_DIR}", flush=True)

results = {"_meta": {"model": MODEL, "basis": PCA_BASES, "ruler_data": RULER_DATA_DIR,
                     "n_per_task": RUN_N, "seed": SEED, "configs": CONFIGS, "ctxlens": CTXLENS,
                     "maxmem": MAXMEM or "single-gpu", "uses_ruler_answer_prefix": True}}
for ctxlen in CTXLENS:
    data_path = os.path.join(RULER_DATA_DIR, str(ctxlen))
    assert os.path.isdir(data_path), f"{data_path} not found -- run setup_ruler_local_canonical.sh"
    df0 = load_local_ruler(data_path, RUN_N, SEED)
    mix = df0["task"].value_counts().to_dict()
    results["_meta"].setdefault("task_mix", {})[str(ctxlen)] = {k: int(v) for k, v in mix.items()}
    print(f"\n=== ctx={ctxlen}: n={len(df0)} across {len(mix)} tasks {mix} ===", flush=True)
    for spec in CONFIGS:
        if spec == "full" and ctxlen in SKIP_FULL_AT:
            print(f"  [full] ctx={ctxlen}: SKIPPED (memory valve)", flush=True); continue
        press, tag = make_press(spec)
        df = df0.copy(); df["predicted_answer"] = None; n_oom = 0
        for i in range(len(df)):
            row = df.iloc[i]
            try:
                with torch.inference_mode():
                    out = pipe(row["context"], questions=[row["question"]], answer_prefix=row["answer_prefix"],
                               press=press, max_new_tokens=int(row["max_new_tokens"]), max_context_length=None)
                df.iat[i, df.columns.get_loc("predicted_answer")] = out["answers"][0]
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if not (isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()): raise
                n_oom += 1; torch.cuda.empty_cache()
                print(f"  [{tag}] ctx={ctxlen}: OOM on row {i}", flush=True)
        scored = df.dropna(subset=["predicted_answer"])
        if not len(scored):
            print(f"  [{tag}] ctx={ctxlen}: ALL OOM ({n_oom})", flush=True); continue
        by_task = calculate_metrics(scored.copy())                               # canonical per-task metric
        macro = round(float(np.mean([v["string_match"] for v in by_task.values()])), 2)
        pex = per_example_scores(scored); n = len(pex); sd = float(np.std(pex))
        micro = round(float(np.mean(pex)), 2); ci = round(1.96 * sd / max(1, n) ** 0.5, 2)
        results.setdefault(tag, {})[str(ctxlen)] = {
            "micro_mean": micro, "micro_ci95": ci, "macro_mean": macro, "n": n, "n_oom": n_oom,
            "by_task": {k: v["string_match"] for k, v in by_task.items()}}
        print(f"  [{tag}] ctx={ctxlen}: micro={micro}±{ci} macro={macro} (n={n}, oom={n_oom})", flush=True)
        print(f"        by task: {results[tag][str(ctxlen)]['by_task']}", flush=True)
        json.dump([{"task": scored.iloc[i]["task"], "answer": list(scored.iloc[i]["answer"]),
                    "needle_token_pos": scored.iloc[i]["needle_token_pos"],
                    "score": pex[i], "pred": scored.iloc[i]["predicted_answer"]} for i in range(n)],
                  open(f"{OUTDIR}/pred_{tag}_{ctxlen}.json", "w"), indent=1)
        json.dump(results, open(f"{OUTDIR}/results.json", "w"), indent=2)
        torch.cuda.empty_cache()
print("LONGCTX_LOCAL_RUN_DONE", flush=True)
