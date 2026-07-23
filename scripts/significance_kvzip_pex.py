#!/usr/bin/env python3
"""GOLD-STANDARD re-gate of §16: paired-OVER-EXAMPLES bootstrap of VarRate vs KVzip (and vs selection/flat).

The task-level test (significance_kvzip.py) is underpowered at n=3 tasks -- its sign test cannot even reach
p<0.25. This consumes the per-example dumps from router_run_pex.py (pex_<tag>_<task>.json) and pairs VarRate
vs KVzip PER EXAMPLE, pooled across the 3 tasks (~600 paired points/cell), which HAS power. Pairing integrity is
checked via the per-task fingerprint `fp` (md5 of gold answers in order) -- both presses must share it.

Reads whatever cells are present, so it can be run incrementally as jobs finish.
  Llama: kvzip_pex_llama/{agnostic,aware}   Qwen: kvzip_pex_qwen/{agnostic,aware}
"""
import glob, json, os, random

RES = os.environ.get("KVZIP_PEX_RES", "/path/to/team_workdir/kvpress_results")   # canonical output root (override via env)
TASKS = ["passage_retrieval_en", "musique", "qasper"]
CELLS = [  # (model, regime, dir, VarRate tag, KVzip tag, extra baselines)
    ("Llama", "agnostic", f"{RES}/kvzip_pex_llama/agnostic", "varrate_kr20", "kvzip_kr20",    ["snapkv_kr20", "adakv_kr20", "pca_kr20", "kvzippin_kr20"]),  # +kvzippin = issue #5 fair-pin agnostic check
    ("Llama", "aware",    f"{RES}/kvzip_pex_llama/aware",    "varrate_kr20", "kvzippin_kr20", ["snapkv_kr20"]),
    ("Qwen",  "agnostic", f"{RES}/kvzip_pex_qwen/agnostic",  "varrate_kr20", "kvzip_kr20",    ["snapkv_kr20", "adakv_kr20", "pca_kr20", "kvzippin_kr20"]),  # +kvzippin = issue #5 fair-pin agnostic check
    ("Qwen",  "aware",    f"{RES}/kvzip_pex_qwen/aware",     "varrate_kr20", "kvzippin_kr20", ["snapkv_kr20"]),
]


def load(d, tag, task):
    f = os.path.join(d, f"pex_{tag}_{task}.json")
    if not os.path.exists(f): return None
    return json.load(open(f))


def bootstrap_ci(diffs, B, rng):
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]


def stratified_bootstrap_ci(cell_diffs, B, rng):
    """ISSUE #4 FIX -- cluster/stratified bootstrap for the pooled estimate: resample WITHIN each
    cell (preserving the model x regime block design) instead of naively pooling 2400 exchangeable
    points, which ignored the stratification and mis-framed a one-cell effect as an overall verdict."""
    N = sum(len(c) for c in cell_diffs)
    means = sorted(
        sum(sum(c[rng.randrange(len(c))] for _ in range(len(c))) for c in cell_diffs) / N
        for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]


def paired(dirp, a_tag, b_tag):
    """Return pooled per-example diffs a-b across the 3 tasks (fingerprint-verified), or None if incomplete."""
    diffs = []
    for t in TASKS:
        A, Bd = load(dirp, a_tag, t), load(dirp, b_tag, t)
        if A is None or Bd is None: return None, f"missing {a_tag if A is None else b_tag}/{t}"
        if A["fp"] != Bd["fp"] or A["n"] != Bd["n"]:
            return None, f"UNPAIRED {t}: fp/n mismatch ({A['fp']}!={Bd['fp']})"
        diffs += [x - y for x, y in zip(A["pex"], Bd["pex"])]
    return diffs, "ok"


def report(diffs, label):
    rng = random.Random(0); m = sum(diffs) / len(diffs)
    lo, hi = bootstrap_ci(diffs, 20000, rng)
    wins = sum(1 for x in diffs if x > 0); ties = sum(1 for x in diffs if x == 0); n = len(diffs)
    v = "TIE (n.s.)" if lo <= 0 <= hi else ("VarRate sig. BETTER" if lo > 0 else "VarRate sig. WORSE")
    print(f"    {label:34s} meanΔ={m:+6.2f}  95%CI[{lo:+6.2f},{hi:+6.2f}]  win/tie {wins}/{ties} of {n}  -> {v}")
    return m, lo, hi


def main():
    print("=" * 96)
    print("GOLD-STANDARD §16 re-gate: paired-OVER-EXAMPLES bootstrap (VarRate - baseline; + => VarRate better)")
    print("=" * 96)
    cell_vk = []   # ISSUE #4 FIX -- keep per-cell diff lists SEPARATE for a stratified pool
    for model, regime, dirp, vr, kz, extra in CELLS:
        print(f"\n### {model}, {regime}   [{dirp}]")
        if not os.path.isdir(dirp):
            print("    (not run yet)"); continue
        d, msg = paired(dirp, vr, kz)
        if d is None:
            print(f"    VarRate vs KVzip: {msg}")
        else:
            report(d, "VarRate vs KVzip"); cell_vk.append(d)
        for b in extra:
            db, _ = paired(dirp, vr, b)
            if db is not None: report(db, f"VarRate vs {b}")
    # The PER-CELL result above (typically 3 ties + 1 loss) is the honest headline. The pooled
    # number below is a STRATIFIED bootstrap, reported only as a secondary summary -- it is
    # dominated by whichever single cell is non-tie, so it must NOT be framed as an overall verdict.
    if cell_vk:   # NOTE #1 FIX -- pool over WHATEVER cells are present (stratified over them); supports incremental runs
        print("\n" + "-" * 96)
        alld = [x for c in cell_vk for x in c]; m = sum(alld) / len(alld)
        lo, hi = stratified_bootstrap_ci(cell_vk, 20000, random.Random(0))
        v = "TIE (n.s.)" if lo <= 0 <= hi else ("VarRate sig. BETTER" if lo > 0 else "VarRate sig. WORSE")
        partial = "" if len(cell_vk) == len(CELLS) else f"/{len(CELLS)} -- PARTIAL"
        print(f"    POOLED (STRATIFIED, {len(cell_vk)} cell{'s' if len(cell_vk) != 1 else ''}{partial}, n={len(alld)})  "
              f"meanΔ={m:+6.2f}  95%CI[{lo:+6.2f},{hi:+6.2f}]  -> {v}")
        print("    NOTE: pool is dominated by the single non-tie cell; the honest headline is the")
        print("          per-cell result above (e.g. 3 ties + 1 loss), NOT this pooled number.")
    print("=" * 96)


if __name__ == "__main__":
    main()
