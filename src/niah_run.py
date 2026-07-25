"""Needle-in-a-Haystack long-context sweep (fig:niah / tab:niah) — CANONICAL port of the ablation branch
src/niah_run.py, fixing the NIAH audit issues:

  R1: the haystack is PINNED (alessiodevoto/paul_graham_essays @ NIAH_HAYSTACK_REV, pre-fetched into the
      canonical HF cache) and loads BEFORE the model, offline. The old silent fallback to LongBench
      narrativeqa -- a different corpus under identical tags -- is REMOVED: any load failure aborts with
      download instructions. A fallback that swaps the protocol is worse than a crash.
  R2: OOM is STRICT by default (raises). NIAH_ALLOW_OOM=1 tolerates per-row OOM but scores it as
      EXCLUDED (acc over answered rows, n_excluded recorded) -- never as a retrieval miss. The old
      OOM->miss default wrote full@128K~0 rows into results.json that looked like data.
  R3: the bare `except Exception -> miss` is removed entirely; non-OOM errors crash the job (they are bugs).
  R4/R6: run-defining metadata (seed mode + per-length seed, haystack src+revision, shard config, model)
      is written INTO results.json (_meta + per-cell seed); artifacts are now self-describing -- the three
      historical SnapKV@64K values (66.7/61.3/48.0) were indistinguishable post-hoc without the SLURM logs.
  R5: the hit metric normalizes separator runs BETWEEN digits (space/comma/period/hyphen), so
      "915,965" / "915 965" / "915-965" all match 915965; strictly a superset of the old comma/space strip.
  R7: NIAH_DUMP_PRED defaults ON (raw generations per cell); per-cell binomial 95% CI printed.
  Seed default is the CONTROLLED protocol (fixed 1234, same needle set at every length = the paper's
      fig:niah); NIAH_SEED=perlen restores the legacy per-length behavior; NIAH_SEED=<int> pins another set.

  NIAH_LENS    = space list of context lengths (default 16384 32768 65536 131072)
  NIAH_DEPTHS  = needle insertion depths %, default "10 30 50 70 90"
  NIAH_VARIANTS= distinct magic-number needles per depth, default 15  -> n = depths*variants per cell
  RUN_CONFIGS  = full,snapkv:0.20,kivi:2,varrate:0.20
  NIAH_MAXMEM  = per-GPU GiB caps, e.g. "10,10" -> forces accelerate to shard the model (needed at 128K)
"""
import os, json, re, sys, random, torch
import numpy as np, pandas as pd
from datasets import load_dataset

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
assert os.path.isfile(PCA_BASES), f"canonical basis missing: {PCA_BASES}"
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/kvpress_results/niah"
LENS = [int(x) for x in os.environ.get("NIAH_LENS", "16384 32768 65536 131072").split()]
DEPTHS = [int(x) for x in os.environ.get("NIAH_DEPTHS", "10 30 50 70 90").split()]
NVAR = int(os.environ.get("NIAH_VARIANTS", "15"))
CONFIGS = os.environ.get("RUN_CONFIGS", "full,snapkv:0.20,kivi:2,varrate:0.20").split(",")
SEED_ENV = os.environ.get("NIAH_SEED", "1234")                                   # default = controlled protocol (fig:niah)
ALLOW_OOM = os.environ.get("NIAH_ALLOW_OOM", "0") == "1"                         # default STRICT: OOM raises
DUMP = os.environ.get("NIAH_DUMP_PRED", "1") == "1"                              # default ON: raw generations per cell
LOG_RANKS = os.environ.get("NIAH_LOG_RANKS", "0") == "1"                         # F3: dump VarRate per-token rank/salience traces
LAYER_STRIDE = int(os.environ.get("NIAH_RANK_LAYER_STRIDE", "1"))                # keep every k-th layer's trace (size knob; see below)
HAY_REV = os.environ.get("NIAH_HAYSTACK_REV", "43e65341c5f16ed179e3bc14f91c9104b5c98399")   # pinned snapshot
os.makedirs(OUTDIR, exist_ok=True)

# --- haystack FIRST (fails fast, before any model load); pinned revision, offline-proof, NO fallback ---
# Load the parquet DIRECTLY from the pinned hub snapshot (the LongBench pattern used repo-wide): the
# datasets library's hub path throws OfflineModeIsEnabled under HF_HUB_OFFLINE=1 even when the files
# are cached, so hub-name loading is not offline-safe -- the snapshot path is.
import glob as _glob
_hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
_snap = f"{_hub}/datasets--alessiodevoto--paul_graham_essays/snapshots/{HAY_REV}"
_files = sorted(_glob.glob(f"{_snap}/data/test-*.parquet"))
if not (os.path.isdir(_snap) and _files):
    raise SystemExit(
        f"FATAL: pinned haystack alessiodevoto/paul_graham_essays@{HAY_REV} not in the cache under {_hub}.\n"
        f"Pre-fetch it with:\n"
        f"  HF_HOME=/path/to/team_workdir/hf_cache huggingface-cli download alessiodevoto/paul_graham_essays "
        f"--repo-type dataset --revision {HAY_REV}\n"
        f"(NO silent fallback: swapping the haystack corpus would silently change the experiment.)")
ds = load_dataset("parquet", data_files=_files, split="train")                    # = the repo's 'test' split files
col = "text" if "text" in ds.column_names else ds.column_names[0]
HAY = "\n\n".join(ds[col]); HAY_SRC = f"paul_graham({col})@{HAY_REV[:8]}"
print(f"haystack src={HAY_SRC} chars={len(HAY):,} (~{len(HAY)//4:,} tok)", flush=True)

from transformers import pipeline
from pca_press import PCAPress
from varrate_press import VarRatePress
from kivi_press import KIVIPress
from kvpress import SnapKVPress
from benchmarks.needle_in_haystack.utils import insert_needle_in_haystack

print("loading pipeline (once)...", flush=True)
# NIAH_MAXMEM caps each GPU's WEIGHT allocation (GiB), forcing accelerate to SHARD the model across GPUs.
# device_map="auto" alone piles an 8B model onto GPU0 (it fits) -> the full 128K K/V cache then OOMs one GPU.
_mk = {}
MAXMEM = os.environ.get("NIAH_MAXMEM", "")
if MAXMEM:
    _mk["max_memory"] = {i: f"{c.strip()}GiB" for i, c in enumerate(MAXMEM.split(","))}
    print(f"forcing model shard with max_memory={_mk['max_memory']}", flush=True)
pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs=_mk, trust_remote_code=True, device_map="auto")
pipe.model.eval(); tok = pipe.tokenizer
print(f"attn_impl={getattr(pipe.model.config,'_attn_implementation','?')} lens={LENS} depths={DEPTHS} nvar={NVAR} "
      f"seed={SEED_ENV} allow_oom={ALLOW_OOM}", flush=True)
print(f"hf_device_map (layers per GPU): {getattr(pipe.model,'hf_device_map','n/a')}", flush=True)

def make_press(spec):
    p = spec.split(":"); name = p[0]
    if name == "full": return None, "full"
    if name == "snapkv":
        kr = float(p[1]); pr = SnapKVPress(); pr.compression_ratio = 1 - kr; return pr, f"snapkv_kr{int(kr*100)}"
    if name == "kivi":
        kb = int(p[1]); vb = int(p[2]) if len(p) > 2 else kb
        return KIVIPress(k_bits=kb, v_bits=vb), f"kivi_k{kb}v{vb}"
    if name == "pca":
        kr = float(p[1]); return PCAPress(PCA_BASES, target_kr=kr), f"pca_kr{int(kr*100)}"
    if name == "varrate":
        kr = float(p[1])
        if LOG_RANKS:                                                             # F3 mechanistic trace (audit F3-1):
            # the sha-pinned canonical VarRatePress has NO log_ranks parameter -- passing one (as
            # the ablation branch's niah_run.py:72 does) raises TypeError here. Tracing lives in the guarded
            # subclass instead, the same one the floor ablation already uses and GPU-proved.
            from varrate_trace_press import VarRateTracePress
            return VarRateTracePress(PCA_BASES, target_kr=kr), f"varrate_kr{int(kr*100)}"
        return VarRatePress(PCA_BASES, target_kr=kr), f"varrate_kr{int(kr*100)}"
    raise ValueError(spec)

CITY = "San Francisco"
def seed_for(L):
    if SEED_ENV == "perlen": return 20260710 + L                                 # legacy per-length behavior
    return int(SEED_ENV)                                                          # fixed needle set across lengths (default)

def build_df(L):
    rng = random.Random(seed_for(L)); rows = []
    for _ in range(NVAR):
        num = rng.randint(100000, 999999)
        needle = f"The special magic {CITY} number is: {num}."
        base = pd.DataFrame([{"context": HAY, "needle": needle,
                              "question": f"What is the special magic {CITY} number?",
                              "answer_prefix": f" The special magic {CITY} number is:", "max_new_tokens": 24}])
        r = insert_needle_in_haystack(base, tok, max_context_length=L, needle_depth=DEPTHS)
        r["num"] = num; rows.append(r)
    return pd.concat(rows, ignore_index=True)

_SEP = re.compile(r"(?<=\d)[\s,\.\-]+(?=\d)")                                     # separator RUNS between digits
def hit(pred, num):
    return 1.0 if str(int(num)) in _SEP.sub("", (pred or "")) else 0.0

_OOM = object()                                                                   # sentinel: excluded, never a miss
results = {"_meta": {"model": MODEL, "haystack": HAY_SRC, "haystack_rev": HAY_REV, "seed_env": SEED_ENV,
                     "maxmem": MAXMEM or "single-gpu", "depths": DEPTHS, "nvar": NVAR, "configs": CONFIGS}}
for L in LENS:
    df0 = build_df(L)
    real_len = len(tok.encode(df0.iloc[0]["context"], add_special_tokens=False))
    print(f"\n== L={L} (real ctx≈{real_len} tok, {len(df0)} needle instances, seed={seed_for(L)}) ==", flush=True)
    for spec in CONFIGS:
        press, tag = make_press(spec); preds = []
        rank_entries = []                                                        # F3: per-example tagged rank traces
        for i in range(len(df0)):
            row = df0.iloc[i]
            if LOG_RANKS and hasattr(press, "_rank_log"): press._rank_log.clear()
            try:
                with torch.inference_mode():
                    out = pipe(row["context"], questions=[row["question"]], answer_prefix=row["answer_prefix"],
                               press=press, max_new_tokens=int(row["max_new_tokens"]), max_context_length=None)
                preds.append(out["answers"][0])
            except torch.cuda.OutOfMemoryError:
                if not ALLOW_OOM: raise                                          # STRICT default: infra failure crashes the job
                preds.append(_OOM); torch.cuda.empty_cache()
                print(f"  OOM(excluded) {tag} L={L} row{i}", flush=True)
            if LOG_RANKS and getattr(press, "_rank_log", None):
                # AUDIT F3-2: tag every trace entry with WHICH needle produced it and WHERE the needle
                # sits, as a fraction of the context. Without this the trace is anonymous and the only
                # possible analysis is a decile mean -- which cannot see a ~12-token needle inside a
                # 6.5k-token decile (a full rank collapse would move that mean by <0.2%). The fraction
                # is char-based and so is robust to the chat-template offset between context tokens and
                # the press's KV indices, which an absolute token index would not be.
                ctx = row["context"]; ndl = f"The special magic {CITY} number is: {int(row['num'])}."
                j = ctx.find(ndl)
                nf = [j / len(ctx), (j + len(ndl)) / len(ctx)] if j >= 0 else None
                for e in press._rank_log:
                    if LAYER_STRIDE > 1 and int(e["layer"]) % LAYER_STRIDE: continue   # size knob
                    e.update(example=i, depth=int(row["needle_depth"]), num=int(row["num"]), needle_frac=nf)
                    rank_entries.append(e)
                press._rank_log.clear()
        ok = [i for i in range(len(df0)) if preds[i] is not _OOM]
        hits = {i: hit(preds[i], df0.iloc[i]["num"]) for i in ok}
        n = len(ok); acc = 100.0 * float(np.mean([hits[i] for i in ok])) if n else float("nan")
        ci = 1.96 * 100.0 * float(np.sqrt(max(acc/100*(1-acc/100), 1e-12) / n)) if n else float("nan")
        by_depth = {int(d): round(100.0 * float(np.mean([hits[i] for i in ok if int(df0.iloc[i]["needle_depth"]) == d]) if
                                  any(int(df0.iloc[i]["needle_depth"]) == d for i in ok) else float("nan")), 1)
                    for d in DEPTHS}
        results.setdefault(tag, {})[str(L)] = {"acc": round(acc, 1), "n": n, "n_excluded": len(df0) - n,
                                               "real_len": real_len, "seed": seed_for(L), "by_depth": by_depth}
        print(f"  [{tag}] L={L}: acc={acc:.1f} (n={n}, ±{ci:.1f}, excluded={len(df0)-n})  by_depth={by_depth}", flush=True)
        if DUMP:                                                                  # raw generations: genuine-vs-spurious is checkable from the artifact
            json.dump([{"depth": int(df0.iloc[i]["needle_depth"]), "num": int(df0.iloc[i]["num"]),
                        "hit": hits.get(i), "pred": (None if preds[i] is _OOM else preds[i])} for i in range(len(df0))],
                      open(f"{OUTDIR}/pred_{tag}_{L}.json", "w"), indent=1)
        if LOG_RANKS and rank_entries:                                           # F3: per-(tag,L) tagged rank trace
            torch.save(rank_entries, f"{OUTDIR}/rank_log_{tag}_{L}.pt")
            print(f"    wrote rank_log_{tag}_{L}.pt ({len(rank_entries)} layer-example entries, "
                  f"stride={LAYER_STRIDE})", flush=True)
            rank_entries = []
        json.dump(results, open(f"{OUTDIR}/results.json", "w"), indent=2)
        torch.cuda.empty_cache()
print("NIAH_DONE", flush=True)
