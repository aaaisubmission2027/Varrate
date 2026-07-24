#!/usr/bin/env python3
"""Paired-over-examples bootstrap for the FLOOR + rmin x stride ablation (tab:rmin / tab:aggfloor).

The published claims are parity claims ("rmin=0 costs nothing", "the floor is slack") plus one
directional claim ("wider stride still helps" at KR10) whose musique cell is n.s. under unpaired CIs
(30.38+-5.81 vs 28.74+-5.53). This consumes the per-example dumps from run_floor_llama_canonical.sh
(RUN_DUMP_PEX=1) and pairs each contrast PER EXAMPLE: paired CIs shrink dramatically, which is exactly
what parity claims need (a tight CI straddling 0 is EVIDENCE OF parity; a wide one is just no power).

Reported PER TASK and pooled per KR block. Pairing integrity via the per-task fingerprint `fp`.
Reads whatever blocks are present (incremental-safe).
"""
import json, os, random

RES = os.environ.get("FLOOR_PEX_RES", "/path/to/team_workdir/kvpress_results/floor_pex_llama")
TASKS = ["passage_retrieval_en", "gov_report", "musique"]
BLOCKS = [  # (block label, dir, [(contrast label, a_tag, b_tag)]): reported as a-b, + => a better
    ("KR20", f"{RES}/kr20", [
        ("rmin0 - default      ", "varrate_rmin0_kr20", "varrate_kr20"),          # tab:rmin parity
    ]),
    ("KR15", f"{RES}/kr15", [
        ("rmin0 - default      ", "varrate_rmin0_kr15", "varrate_kr15"),
        ("default - flat       ", "varrate_kr15", "pca_kr15"),
    ]),
    ("KR10", f"{RES}/kr10", [
        ("rmin0 - default      ", "varrate_rmin0_kr10", "varrate_kr10"),          # floor still slack?
        ("s64 - default        ", "varrate_s64_kr10", "varrate_kr10"),            # "wider stride still helps"
        ("rmin0+s64 - default  ", "varrate_rmin0_s64_kr10", "varrate_kr10"),
        ("default - flat       ", "varrate_kr10", "pca_kr10"),
    ]),
]


def load(d, tag, task):
    f = os.path.join(d, f"pex_{tag}_{task}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def boot_ci(diffs, B, rng):
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]


def report(diffs, label, indent="    "):
    rng = random.Random(0); m = sum(diffs) / len(diffs)
    lo, hi = boot_ci(diffs, 20000, rng)
    v = "TIE (n.s.)" if lo <= 0 <= hi else ("sig. BETTER" if lo > 0 else "sig. WORSE")
    print(f"{indent}{label:46s} meanΔ={m:+6.2f}  95%CI[{lo:+6.2f},{hi:+6.2f}]  n={len(diffs)}  -> {v}")


def main():
    print("=" * 100)
    print("Floor + rmin x stride paired-over-examples bootstrap (a - b; + => first named config better)")
    print("=" * 100)
    for block, dirp, contrasts in BLOCKS:
        print(f"\n### {block}   [{dirp}]")
        if not os.path.isdir(dirp):
            print("    (not run yet)"); continue
        for label, a, b in contrasts:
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
