#!/usr/bin/env python3
"""Paired-over-examples bootstrap for the SIGNAL+ALLOCATION ablation (tab:ablation / tab:qwensig).

The published claims rest on unpaired per-task CI eyeballing, and two are fragile under that reading:
"fisher ties mass on every task" holds on Qwen gov by a 0.08 margin, and "water-filling beats fixed-split
on every non-retrieval task" is n.s. on Qwen musique (28.66+-5.27 vs 26.5+-5.08). This consumes the
per-example dumps from run_sigalloc_{llama,qwen}_canonical.sh (RUN_DUMP_PEX=1) and pairs each contrast
PER EXAMPLE, which has the power those claims need.

Reported PER TASK (the claims are per-task) and pooled across the 3 tasks per cell. Pairing integrity via
the per-task fingerprint `fp` (md5 of gold answers). Reads whatever cells are present (incremental-safe).
"""
import json, os, random

RES = os.environ.get("SIGALLOC_PEX_RES", "/path/to/team_workdir/kvpress_results")   # canonical output root (override via env)
TASKS = ["passage_retrieval_en", "gov_report", "musique"]
VR, FI = "varrate_kr20", "varrate_fisher_waterfill_kr20"
FX, RD, FLAT = "varrate_mass_fixed_kr20", "varrate_random_waterfill_kr20", "pca_kr20"
CONTRASTS = [  # (label, a_tag, b_tag): reported as a-b, + => a better
    ("mass - fisher   ", VR, FI),      # the tie claim ("within the CI of the default on every task")
    ("mass - fixed    ", VR, FX),      # allocation axis ("wf beats fixed on every non-retrieval task")
    ("mass - random   ", VR, RD),      # signal axis vs noise
    ("mass - flat     ", VR, FLAT),    # the headline recovery
    ("fisher - flat   ", FI, FLAT),    # does the 2nd-order signal recover flat's gap too?
]
CELLS = [(m, r, f"{RES}/sigalloc_pex_{m.lower()}/{r}") for m in ("Llama", "Qwen") for r in ("aware", "agnostic")]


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
    print(f"{indent}{label:42s} meanΔ={m:+6.2f}  95%CI[{lo:+6.2f},{hi:+6.2f}]  n={len(diffs)}  -> {v}")


def main():
    print("=" * 100)
    print("Signal+allocation paired-over-examples bootstrap (a - b; + => first named config better)")
    print("=" * 100)
    for model, regime, dirp in CELLS:
        print(f"\n### {model}, {regime}   [{dirp}]")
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
