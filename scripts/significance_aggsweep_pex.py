#!/usr/bin/env python3
"""Paired-over-examples bootstrap for the AGGRESSIVE-BUDGET sweep (tab:aggbudget).

The published boundary claims -- "SnapKV matches or beats VarRate at KR8", "parity returns by KR10
(Llama) / KR12 (Qwen)", "still beats the flat codec throughout", and the KIVI reference sentence --
rest on unpaired per-task CI eyeballing (several cells overlap: Llama-KR8 musique 27.0 vs 20.8 within
+-5.5/+-4.9; every 'parity' cell). This consumes the per-example dumps from
run_aggsweep_{llama,qwen}_canonical.sh (RUN_DUMP_PEX=1) and pairs each contrast PER EXAMPLE.

Reported PER TASK and pooled per contrast. Pairing integrity via the per-task fingerprint `fp`.
Reads whatever cells are present (incremental-safe).
"""
import json, os, random

RES = os.environ.get("AGGSW_PEX_RES", "/path/to/team_workdir/kvpress_results")
TASKS = ["passage_retrieval_en", "gov_report", "musique"]
CONTRASTS = [  # (label, a_tag, b_tag): reported as a-b, + => a better
    ("VarRate - SnapKV @KR8 ", "varrate_kr8",  "snapkv_kr8"),    # "SnapKV matches or beats VarRate at KR8"
    ("VarRate - SnapKV @KR10", "varrate_kr10", "snapkv_kr10"),   # "parity returns by KR10 (Llama)"
    ("VarRate - SnapKV @KR12", "varrate_kr12", "snapkv_kr12"),   # "... / KR12 (Qwen)"
    ("VarRate - flat   @KR8 ", "varrate_kr8",  "pca_kr8"),       # "still beats the flat codec throughout"
    ("VarRate - flat   @KR10", "varrate_kr10", "pca_kr10"),
    ("VarRate - flat   @KR12", "varrate_kr12", "pca_kr12"),
    ("VarRate@KR12 - KIVI-2 ", "varrate_kr12", "kivi_k2v2"),     # the memory-matched quantization reference
]
import glob as _glob
CELLS = [("Llama", f"{RES}/aggsweep_pex_llama"), ("Qwen", f"{RES}/aggsweep_pex_qwen")]   # model ROOT; slices live in subdirs


def load(d, tag, task):
    # KR-slices write pex to per-slice subdirs (kr8/kr10/kr12) -- and the old monolith used aware/.
    # Glob both layouts; per-(tag,task) pex files never collide across slices, so the first hit is THE cell.
    hits = _glob.glob(os.path.join(d, "*", f"pex_{tag}_{task}.json")) + \
           _glob.glob(os.path.join(d, f"pex_{tag}_{task}.json"))
    return json.load(open(hits[0])) if hits else None


def boot_ci(diffs, B, rng):
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]


def report(diffs, label, indent="    "):
    rng = random.Random(0); m = sum(diffs) / len(diffs)
    lo, hi = boot_ci(diffs, 20000, rng)
    v = "TIE (n.s.)" if lo <= 0 <= hi else ("sig. BETTER" if lo > 0 else "sig. WORSE")
    print(f"{indent}{label:44s} meanΔ={m:+6.2f}  95%CI[{lo:+6.2f},{hi:+6.2f}]  n={len(diffs)}  -> {v}")


def main():
    print("=" * 100)
    print("Aggressive-budget sweep paired-over-examples bootstrap (a - b; + => first named config better)")
    print("=" * 100)
    for model, dirp in CELLS:
        print(f"\n### {model}, aware   [{dirp}]")
        if not os.path.isdir(dirp):
            print("    (not run yet)"); continue
        for label, a, b in CONTRASTS:
            pooled = []
            for t in TASKS:
                A, Bd = load(dirp, a, t), load(dirp, b, t)
                if A is None or Bd is None:
                    print(f"    {label} / {t}: missing {a if A is None else b}"); pooled = None; break
                if A["fp"] != Bd["fp"] or A["n"] != Bd["n"]:
                    print(f"    {label} / {t}: UNPAIRED (fp/n mismatch)"); pooled = None; break
                d = [x - y for x, y in zip(A["pex"], Bd["pex"])]
                report(d, f"{label} | {t}")
                pooled += d
            if pooled:
                report(pooled, f"{label} | POOLED (3 tasks)", indent="    ** ")
            print()
    print("=" * 100)


if __name__ == "__main__":
    main()
