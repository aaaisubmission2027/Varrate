"""NIAH scaling significance (review follow-up F1/F2) -- canonical port of the ablation branch
src/analyze_niah_scaling.py, with the statistics rebuilt for the design that was actually run.

WHY THE STATISTICS CHANGED (audit F1-1/F1-2/F1-3):
  The controlled NIAH protocol fixes the needle set per seed (niah_run.py seed_for(): a fixed
  NIAH_SEED gives the SAME magic numbers at EVERY length), so example i at 32K/64K/128K is the SAME
  needle at the same depth. Verified empirically: md5 of the (depth,num) sequence is identical across
  all four lengths in the canonical dumps. The comparison across lengths is therefore PAIRED.
    * The original used a two-proportion z-test, which assumes INDEPENDENT samples -- wrong family for
      paired data (it throws away the pairing and inflates the variance).
    * It also tested each length against "all OTHER lengths pooled". On real canonical data that null
      flags EVERY length as significant, including 16K/128K as "SIGNIFICANTLY HIGHER" (p=3e-07) --
      an artifact of comparing a cell against a bimodal mixture, not a finding. The scientific
      questions are pairwise: is 64K below its neighbours (the DIP), and is 128K above 64K (the
      RECOVERY).
    * It applied no multiple-comparison control while running one test per (config, length).
  This version therefore uses, per (config, length-pair):
    - McNemar's EXACT test on the discordant pairs (the correct paired test; exact, so it is valid at
      the boundary proportions -- several cells sit at 100%, where a normal approximation is poor),
    - a paired percentile bootstrap CI on the accuracy difference (same convention as this repo's
      other significance scripts),
    - Holm-Bonferroni correction across the whole family of tests,
    - and pairing is VERIFIED by fingerprint before any paired test runs (refuses, loudly, if the
      needle sets differ -- e.g. if someone pools runs made with NIAH_SEED=perlen).
  Per-length Wilson CIs (kept from the original, which was correct) are still printed for display.

  Seed coverage is printed and enforced per pair (audit F1-2): each pair is computed only over the
  seed-runs that contain BOTH lengths, so an unbalanced pool can never silently skew a comparison.
  `hit: null` rows (OOM-excluded by the canonical runner) are skipped, not coerced (audit F1-8: the
  original did float(r["hit"]) and would crash with TypeError on canonical dumps).

Usage:
  python analyze_niah_scaling.py --group llama=/path/seed1234,/path/seed5678,/path/seed9012
  python analyze_niah_scaling.py --group llama=... --group qwen=...      # F2 cross-model table
  optional: --pairs 65536:32768,131072:65536   --out analysis.json
"""
import argparse, glob, hashlib, json, math, os, random, re
from collections import defaultdict

PRED_RE = re.compile(r"pred_(.+)_(\d+)\.json$")
DEFAULT_PAIRS = [(65536, 32768), (131072, 65536), (65536, 16384)]   # dip vs neighbour, recovery, dip vs short
BOOT = 20000


# ---------------------------------------------------------------- loading
def load_dir(d):
    """Returns (seed_label, {tag: {L: [(depth, num, hit), ...]}}, n_excluded)."""
    per = defaultdict(dict); excl = 0
    for path in sorted(glob.glob(os.path.join(d, "pred_*.json"))):
        m = PRED_RE.search(os.path.basename(path))
        if not m: continue
        tag, L = m.group(1), int(m.group(2))
        rows = json.load(open(path))
        keep = [(r["depth"], r["num"], float(r["hit"])) for r in rows if r.get("hit") is not None]
        excl += len(rows) - len(keep)                                  # audit F1-8: skip, never coerce None
        per[tag][L] = keep
    seed = "?"
    rj = os.path.join(d, "results.json")
    if os.path.exists(rj):                                            # canonical runner records the seed
        seed = str(json.load(open(rj)).get("_meta", {}).get("seed_env", "?"))
    return seed, per, excl


def fingerprint(rows):
    return hashlib.md5(str([(d, n) for d, n, _ in rows]).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- statistics
def wilson_ci(hits, n, z=1.96):
    if n == 0: return float("nan"), float("nan")
    p = hits / n; denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar: under H0 each discordant pair flips with prob 1/2, so b~Bin(b+c,1/2).
    Exact (not chi-square) because several cells sit at 0/100% where approximations fail."""
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_boot_ci(pairs, B=BOOT, seed=0):
    """Percentile bootstrap CI on mean(a)-mean(b) over paired examples (percentage points).
    Resamples PAIRS (not the two arms independently), which is what preserves the pairing."""
    n = len(pairs)
    if n == 0: return float("nan"), float("nan")
    rng = random.Random(seed)
    diffs = [a - b for a, b in pairs]
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return 100.0 * means[int(0.025 * B)], 100.0 * means[int(0.975 * B)]


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (audit F1-3)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m; running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- reporting
def per_length_table(name, blocks):
    print(f"\n=== {name}: per-length accuracy (pooled over seeds; Wilson 95% CI) ===")
    tags = sorted({t for _, per, _ in blocks for t in per})
    for tag in tags:
        cover = {}
        for seed, per, _ in blocks:
            for L, rows in per.get(tag, {}).items():
                cover.setdefault(L, []).append((seed, len(rows)))
        print(f"  [{tag}]")
        for L in sorted(cover):
            rows = [r for _, per, _ in blocks for r in per.get(tag, {}).get(L, [])]
            x, n = sum(h for _, _, h in rows), len(rows)
            lo, hi = wilson_ci(x, n)
            seeds = ",".join(f"{s}(n={c})" for s, c in cover[L])
            print(f"    L={L:>6}: {100*x/n:5.1f}%  n={n:<4} CI[{100*lo:5.1f},{100*hi:5.1f}]   seeds: {seeds}")


def paired_tests(name, blocks, pairs):
    """Paired McNemar + bootstrap per (tag, length-pair), Holm-corrected across the family."""
    tests = []
    tags = sorted({t for _, per, _ in blocks for t in per})
    for tag in tags:
        for A, B in pairs:
            acc, seeds_used, bad = [], [], None
            for seed, per, _ in blocks:
                ra, rb = per.get(tag, {}).get(A), per.get(tag, {}).get(B)
                if not ra or not rb: continue                          # audit F1-2: pair only where BOTH exist
                if len(ra) != len(rb) or fingerprint(ra) != fingerprint(rb):
                    bad = f"seed {seed}: needle sets differ ({fingerprint(ra)} vs {fingerprint(rb)})"
                    continue
                acc += [(ha, hb) for (_, _, ha), (_, _, hb) in zip(ra, rb)]
                seeds_used.append(f"{seed}(n={len(ra)})")
            if not acc: continue
            b = sum(1 for ha, hb in acc if ha > hb)                    # A hit, B miss
            c = sum(1 for ha, hb in acc if ha < hb)                    # A miss, B hit
            d = 100.0 * (sum(ha for ha, _ in acc) - sum(hb for _, hb in acc)) / len(acc)
            lo, hi = paired_boot_ci(acc)
            tests.append({"tag": tag, "A": A, "B": B, "n_pairs": len(acc), "b": b, "c": c,
                          "delta_pp": round(d, 2), "ci95": [round(lo, 2), round(hi, 2)],
                          "p_mcnemar": mcnemar_exact(b, c), "seeds": seeds_used, "warn": bad})
    if not tests:
        print(f"\n=== {name}: no paired comparisons available (need >=2 lengths in the same run dir) ==="); return tests
    for t, padj in zip(tests, holm([t["p_mcnemar"] for t in tests])): t["p_holm"] = padj
    print(f"\n=== {name}: PAIRED length comparisons -- McNemar exact + paired bootstrap "
          f"(Holm-corrected over {len(tests)} tests) ===")
    print("  same needle set at both lengths (fingerprint-verified); A-B in percentage points")
    for t in tests:
        A, B = f"{t['A']//1024}K", f"{t['B']//1024}K"
        sig = "n.s." if t["p_holm"] >= 0.05 else ("A>B" if t["delta_pp"] > 0 else "A<B")
        label = {"65536:32768": "DIP vs neighbour", "131072:65536": "RECOVERY", "65536:16384": "DIP vs short"}.get(
            f"{t['A']}:{t['B']}", "")
        print(f"    [{t['tag']:<16}] {A:>5} vs {B:<5} Δ={t['delta_pp']:+6.1f}pp CI[{t['ci95'][0]:+6.1f},{t['ci95'][1]:+6.1f}]"
              f"  b/c={t['b']}/{t['c']}  n={t['n_pairs']:<4} p={t['p_mcnemar']:.2e} p_holm={t['p_holm']:.2e}  {sig:<4} {label}")
        if t["warn"]: print(f"      WARNING {t['warn']}")
        print(f"      seeds: {', '.join(t['seeds'])}")
    return tests


def cross_group_table(names, groups):
    """F2: side-by-side accuracy-by-length across groups (e.g. llama vs qwen)."""
    all_tags = sorted(set().union(*[{t for _, per, _ in b for t in per} for b in groups]))
    for tag in all_tags:
        pooled = []
        for b in groups:
            acc = defaultdict(list)
            for _, per, _ in b:
                for L, rows in per.get(tag, {}).items(): acc[L] += rows
            pooled.append(acc)
        lens = sorted(set().union(*[set(p) for p in pooled]))
        if not lens: continue
        print(f"\n=== cross-group comparison [{tag}] ===")
        print("  L".ljust(10) + "".join(n.rjust(18) for n in names))
        for L in lens:
            row = f"  {L}".ljust(10)
            for p in pooled:
                rows = p.get(L)
                row += ("n/a".rjust(18) if not rows else
                        f"{100*sum(h for _,_,h in rows)/len(rows):5.1f}% (n={len(rows)})".rjust(18))
            print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="NAME=dir1,dir2,... (one dir per seed-run)")
    ap.add_argument("--pairs", default=None, help="A:B,A:B  (default 65536:32768,131072:65536,65536:16384)")
    ap.add_argument("--out", default=None, help="write full results + provenance to this JSON")
    args = ap.parse_args()
    pairs = DEFAULT_PAIRS if not args.pairs else [tuple(int(x) for x in p.split(":")) for p in args.pairs.split(",")]

    names, groups, prov = [], [], {"groups": {}, "pairs": [list(p) for p in pairs]}
    for g in args.group:
        name, dirs = g.split("=", 1); dirs = dirs.split(",")
        blocks = []
        for d in dirs:
            if not os.path.isdir(d):                                   # audit F1-6: fail loudly, never silently drop a seed
                raise SystemExit(f"FATAL: group '{name}' dir does not exist: {d}")
            seed, per, excl = load_dir(d)
            if not per:
                raise SystemExit(f"FATAL: no pred_*.json in {d} (was NIAH_DUMP_PRED=1 set?)")
            blocks.append((seed, per, excl))
            print(f"  loaded {d}  seed={seed}  tags={sorted(per)}  excluded_rows={excl}")
        names.append(name); groups.append(blocks)
        prov["groups"][name] = [{"dir": d, "seed": b[0], "excluded": b[2]} for d, b in zip(dirs, blocks)]

    results = {}
    for name, blocks in zip(names, groups):
        per_length_table(name, blocks)
        results[name] = paired_tests(name, blocks, pairs)
    if len(names) > 1:
        cross_group_table(names, groups)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)   # --out into a fresh dir must work
        json.dump({"provenance": prov, "tests": results}, open(args.out, "w"), indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
