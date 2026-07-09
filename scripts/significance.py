#!/usr/bin/env python3
"""Paired significance tests over the 16 LongBench tasks, for both models. Reproduces §19.

Per-task scores are paired (same tasks, same 200 examples, greedy decoding), so we test the 16 per-task differences:
  * mean difference
  * 20 000-sample paired bootstrap 95% CI   -- a claim is supported only if this excludes zero
  * exact two-sided sign test               -- distribution-free, but underpowered at n=16 (and ties are dropped)

Cells come from the hardened assemblers (explicit per-model sources; duplicate keys raise), so this cannot silently
mix models the way the original globbing assembler did.

Run:  python scripts/significance.py [--boot 20000] [--seed 0]
"""
import argparse, importlib.util, math, os, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINES = [("pyramidkv_kr20", "PyramidKV"), ("kivi_k4v4", "KIVI-4 †"), ("snapkv_kr20", "SnapKV"),
             ("adakv_kr20", "Ada-KV"), ("kivi_k2v2", "KIVI-2"), ("pca_kr20", "flat")]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def bootstrap_ci(d, B, rng):
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]


def sign_test(d):
    """Exact two-sided sign test; ties dropped."""
    nz = [x for x in d if abs(x) > 1e-9]
    n = len(nz)
    if n == 0:
        return 1.0, 0, 0
    k = sum(1 for x in nz if x > 0)
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1))
    return min(1.0, 2 * tail / 2 ** n), k, n


def main(boot, seed):
    rng = random.Random(seed)
    models = [("Llama-3.1-8B", _load("al", "scripts/assemble_longbench16.py")),
              ("Qwen2.5-7B",   _load("aq", "scripts/assemble_qwen16.py"))]
    for name, mod in models:
        cell, tasks = mod.collect(), mod.TASKS
        vr = [cell[("varrate_kr20", t)] for t in tasks]
        print(f"\n### {name} — VarRate − baseline, paired over {len(tasks)} tasks")
        print(f"{'baseline':12s} {'mean diff':>10s} {'95% bootstrap CI':>22s} {'wins':>7s} {'sign p':>9s}  verdict")
        print("-" * 84)
        for tag, label in BASELINES:
            d = [a - cell[(tag, t)] for a, t in zip(vr, tasks)]
            m = sum(d) / len(d)
            lo, hi = bootstrap_ci(d, boot, rng)
            p, k, n = sign_test(d)
            if lo > 0:   verdict = "significant (VarRate better)"
            elif hi < 0: verdict = "significant (VarRate WORSE)"
            else:        verdict = "tie (n.s.)"
            print(f"{label:12s} {m:+10.2f} {f'[{lo:+.2f}, {hi:+.2f}]':>22s} {f'{k}/{n}':>7s} {p:9.3f}  {verdict}")
        print("† KIVI-4 stores 31.96% of the cache (1.55x everyone else) — not a matched comparison.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.boot, a.seed)
