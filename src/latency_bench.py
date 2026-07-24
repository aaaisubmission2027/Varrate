"""Real wall-clock latency/throughput measurement (tab:latency) -- CANONICAL port of the ablation branch
src/latency_bench.py, fixing the latency-audit issues:

  L2 (the big one): the original called torch.cuda.empty_cache() INSIDE the timing loop, after every
      timed example. Each measurement therefore started with a drained allocator and paid fresh
      cudaMalloc costs -- and that penalty is NOT uniform across configs: VarRate allocates large
      transient tensors per layer (cproj [L,maxr], kvh, rotate buffers) while full/SnapKV allocate
      almost nothing extra, so VarRate's measured overhead was inflated by allocator behaviour that
      is not part of the method. Here empty_cache() runs ONCE per config BEFORE warmup (equal
      starting state for every config) and NEVER between timed examples -- matching the stricter
      convention already used by the canonical code/efficiency_bench_v3.py.
  L3: the compress-time accumulator was reset at `i == WARMUP`, i.e. AFTER that example had already
      run, so it covered 17 examples while `totals` covered 18 -> calls_per_example computed as 30.22
      instead of 32 and the compress fraction was understated by 5.6%. Warmup is now a separate loop
      and the reset happens between the loops, so the two windows match exactly (asserted).
  L5: configs ran in one fixed order (full first = coldest = inflated baseline = understated deltas).
      RUN_REPEATS (default 2) now runs the config list in ALTERNATING order (forward, reversed, ...)
      and the per-repeat means are reported, so an order effect is visible instead of assumed absent.
  L6: per-config dispersion is reported (std/sem) AND -- because every config sees the SAME examples
      in the same order -- a PAIRED per-example bootstrap CI on the overhead vs full is computed.
      That is what decides whether +41.8% is separated from +1.9%; the original printed only means.
  L7: canonical env; LongBench snapshot PINNED (LONGBENCH_REV) instead of newest-in-cache glob.
  L8: generation length is recorded per example (mean/median gen tokens + max_new_tokens), since the
      retrieval-vs-summarization contrast is driven by generation length, which was never reported.
  L9/L1: results.json is self-describing (_meta: model, basis, snapshot rev, regime, host, repeats,
      warmup, exclusive hint) and per-example times are stored, so the table is regenerable and
      re-analysable -- the original left no log, no json and no code on main.

  RUN_TASKS   = space list of LongBench tasks (default "passage_retrieval_en gov_report")
  RUN_CONFIGS = comma list: full | snapkv:KR | varrate:KR | pca:KR | kivi:KB[:VB]
  RUN_N       = examples sampled per task (default 20); RUN_WARMUP discarded (default 2) -> n = N-WARMUP
  RUN_REPEATS = timing repeats with alternating config order (default 2)
"""
import os, sys, glob, json, time, socket, functools, random
import numpy as np
import torch
from datasets import load_dataset
from transformers import pipeline
from pca_press import PCAPress
from varrate_press import VarRatePress
from kivi_press import KIVIPress
from kvpress import SnapKVPress

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
assert os.path.isfile(PCA_BASES), f"canonical basis missing: {PCA_BASES}"
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/kvpress_results/latency_canonical"
TASKS = os.environ.get("RUN_TASKS", "passage_retrieval_en gov_report").split()
CONFIGS = os.environ.get("RUN_CONFIGS", "full,snapkv:0.20,varrate:0.20,kivi:2:2").split(",")
N = int(os.environ.get("RUN_N", "20"))
WARMUP = int(os.environ.get("RUN_WARMUP", "2"))                                   # discarded per config (kernel-compile/alloc + lazy basis load)
REPEATS = int(os.environ.get("RUN_REPEATS", "2"))                                 # alternating config order -> order effect is measurable
QUERY_AWARE = os.environ.get("QUERY_AWARE", "1") == "1"                           # question appended to context (the regime of the paper's timings)
assert N > WARMUP, f"RUN_N ({N}) must exceed RUN_WARMUP ({WARMUP})"
os.makedirs(OUTDIR, exist_ok=True)


def make_press(spec):
    p = spec.split(":"); name = p[0]
    if name == "full": return None, "full"
    if name == "snapkv":
        kr = float(p[1]); pr = SnapKVPress(); pr.compression_ratio = 1 - kr; return pr, f"snapkv_kr{int(kr*100)}"
    if name == "varrate":
        kr = float(p[1]); return VarRatePress(PCA_BASES, target_kr=kr), f"varrate_kr{int(kr*100)}"
    if name == "pca":
        kr = float(p[1]); return PCAPress(PCA_BASES, target_kr=kr), f"pca_kr{int(kr*100)}"
    if name == "kivi":
        kb = int(p[1]); vb = int(p[2]) if len(p) > 2 else kb
        return KIVIPress(k_bits=kb, v_bits=vb), f"kivi_k{kb}v{vb}"
    raise ValueError(spec)


def time_compress(press):
    """Monkey-patch this press instance's compress() to accumulate CUDA-synced wall-clock time,
    isolating the compression step (salience/PCA/RoPE) from the rest of the forward pass."""
    if press is None: return None
    orig = press.compress
    acc = {"s": 0.0, "n": 0}

    @functools.wraps(orig)
    def wrapped(*a, **kw):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = orig(*a, **kw)
        torch.cuda.synchronize(); acc["s"] += time.perf_counter() - t0; acc["n"] += 1
        return out
    press.compress = wrapped
    return acc


print("loading pipeline (once)...", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs={}, trust_remote_code=True, device_map="auto")
pipe.model.eval(); tok = pipe.tokenizer
NLAYERS = pipe.model.config.num_hidden_layers
print(f"pipeline loaded | attn_impl={getattr(pipe.model.config,'_attn_implementation','?')} "
      f"| query_aware={QUERY_AWARE} | layers={NLAYERS} | host={socket.gethostname()}", flush=True)
hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
LONGBENCH_REV = os.environ.get("LONGBENCH_REV", "2e9ade51ebf45d98942056c0716234f9d5d257d5")   # pinned Table-1/2 snapshot
snap = f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/{LONGBENCH_REV}"
assert os.path.isdir(snap), f"canonical LongBench snapshot {LONGBENCH_REV} not found under {hub}"


def run_one(row, press):
    """One timed pipe() call. Returns (wall_seconds, gen_tokens)."""
    context = row["context"] + row["question"] if QUERY_AWARE else row["context"]
    q = [""] if QUERY_AWARE else [row["question"]]
    mnt = int(row["max_new_tokens"]); ap = row["answer_prefix"]
    with torch.inference_mode():
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = pipe(context, questions=q, answer_prefix=ap, press=press, max_new_tokens=mnt, max_context_length=None)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
    return dt, len(tok.encode(out["answers"][0] or "", add_special_tokens=False))


def boot_ci(vals, B=20000, seed=0):
    rng = random.Random(seed); n = len(vals)
    m = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


meta = {"model": MODEL, "basis": PCA_BASES, "longbench_rev": LONGBENCH_REV, "query_aware": QUERY_AWARE,
        "n_sampled": N, "warmup": WARMUP, "repeats": REPEATS, "configs": CONFIGS, "layers": NLAYERS,
        "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID", "none"),
        "exclusive": os.environ.get("SLURM_JOB_OVERSUBSCRIBE", os.environ.get("SLURM_EXCLUSIVE", "unknown"))}
results = {"_meta": meta}
per_example = {}                                                                  # tag -> task -> {rep: [times]}

for task in TASKS:
    df = load_dataset("parquet", data_files=glob.glob(f"{snap}/{task}/*.parquet"), split="train").to_pandas()
    df = df.sample(n=min(N, len(df)), random_state=42).reset_index(drop=True)     # SAME examples for every config -> pairing is valid
    ctx_tokens = [len(tok.encode(df["context"].iloc[i] + (df["question"].iloc[i] if QUERY_AWARE else ""),
                                 add_special_tokens=False)) for i in range(WARMUP, len(df))]
    print(f"\n== {task}: n={len(df)-WARMUP} measured (+{WARMUP} warmup), mean ctx={np.mean(ctx_tokens):.0f} tok, "
          f"max_new_tokens={int(df['max_new_tokens'].iloc[0])} ==", flush=True)
    for rep in range(REPEATS):
        order = list(CONFIGS) if rep % 2 == 0 else list(CONFIGS)[::-1]             # L5: alternate config order per repeat
        print(f"  -- repeat {rep} (order: {','.join(order)}) --", flush=True)
        for spec in order:
            press, tag = make_press(spec)
            acc = time_compress(press)
            torch.cuda.empty_cache()                                              # L2: ONCE per config, BEFORE warmup -- equal starting state
            for i in range(WARMUP):                                               # warmup loop (discarded; also absorbs lazy basis load)
                run_one(df.iloc[i], press)
            if acc is not None: acc["s"] = 0.0; acc["n"] = 0                       # L3: reset BETWEEN loops -> windows match exactly
            times, gens = [], []
            for i in range(WARMUP, len(df)):                                       # measured loop -- NO empty_cache inside (L2)
                dt, g = run_one(df.iloc[i], press); times.append(dt); gens.append(g)
            n = len(times)
            if acc is not None:
                assert acc["n"] == n * NLAYERS, f"compress-call bookkeeping off: {acc['n']} != {n}*{NLAYERS}"
            st = per_example.setdefault(tag, {}).setdefault(task, {})
            st[f"rep{rep}"] = [round(t, 4) for t in times]
            cell = results.setdefault(tag, {}).setdefault(task, {})
            cell[f"rep{rep}_mean_s"] = round(float(np.mean(times)), 3)
            cell[f"rep{rep}_std_s"] = round(float(np.std(times, ddof=1)), 3)
            if acc is not None and n:
                cell[f"rep{rep}_compress_s_per_call"] = round(acc["s"] / acc["n"], 5)
                cell[f"rep{rep}_compress_frac"] = round((acc["s"] / n) / float(np.mean(times)), 4)   # total compress per example / wallclock
            cell.update(n=n, mean_ctx_tokens=round(float(np.mean(ctx_tokens)), 1),
                        mean_gen_tokens=round(float(np.mean(gens)), 1), median_gen_tokens=float(np.median(gens)),
                        max_new_tokens=int(df["max_new_tokens"].iloc[0]))
            print(f"    [{tag}] rep{rep}: {np.mean(times):.3f}s ±{np.std(times, ddof=1):.3f} "
                  f"(gen≈{np.mean(gens):.0f} tok)" +
                  (f"  compress={cell[f'rep{rep}_compress_frac']*100:.1f}% of wallclock" if acc is not None else ""), flush=True)
            json.dump(results, open(f"{OUTDIR}/latency.json", "w"), indent=2)
            json.dump(per_example, open(f"{OUTDIR}/latency_per_example.json", "w"), indent=1)

# ---- PAIRED analysis vs full (L6): same examples through every config -> paired deltas ----
print("\n" + "=" * 96)
print("PAIRED overhead vs full (per-example, repeats averaged; 95% bootstrap CI over examples)")
print("=" * 96)
summary = {}
for task in TASKS:
    base = per_example.get("full", {}).get(task)
    if not base: continue
    bavg = [float(np.mean([base[k][i] for k in base])) for i in range(len(next(iter(base.values()))))]
    print(f"\n### {task}   full = {np.mean(bavg):.3f}s")
    for tag in per_example:
        if tag == "full" or task not in per_example[tag]: continue
        c = per_example[tag][task]
        cavg = [float(np.mean([c[k][i] for k in c])) for i in range(len(bavg))]
        d = [100.0 * (cavg[i] - bavg[i]) / bavg[i] for i in range(len(bavg))]      # per-example % overhead
        lo, hi = boot_ci(d)
        v = "n.s. (CI spans 0)" if lo <= 0 <= hi else ("SLOWER" if lo > 0 else "FASTER")
        print(f"    {tag:16s} mean={np.mean(cavg):.3f}s   overhead={np.mean(d):+6.1f}%  95%CI[{lo:+6.1f},{hi:+6.1f}]  -> {v}")
        summary.setdefault(task, {})[tag] = {"mean_s": round(float(np.mean(cavg)), 3),
                                             "overhead_pct": round(float(np.mean(d)), 1),
                                             "ci95": [round(lo, 1), round(hi, 1)], "verdict": v}
    summary.setdefault(task, {})["full"] = {"mean_s": round(float(np.mean(bavg)), 3)}
results["_paired_summary"] = summary
json.dump(results, open(f"{OUTDIR}/latency.json", "w"), indent=2)
print("\nLATENCY_RUN_DONE", flush=True)
