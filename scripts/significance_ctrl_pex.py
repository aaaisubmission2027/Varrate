#!/usr/bin/env python3
"""Paired-over-examples bootstrap for the NEGATIVE CONTROLS (tab:controls): the published separation
claims currently rest on eyeballing unpaired per-task CIs, and two of them don't survive that reading
(shuffle-vs-flat on Qwen musique, 7.5 vs 8.5 within +-1.8/+-2.0; Llama position ties mass on gov/musique).
This consumes the per-example dumps from the canonical rerun (run_ctrl_{llama,qwen}_canonical.sh with
RUN_DUMP_PEX=1) and pairs each contrast PER EXAMPLE, which has the power the claims need.

Reported PER TASK (the paper's claims are per-task: "shuffle drops below flat on retrieval") and pooled
across the 3 tasks per cell. Pairing integrity via the per-task fingerprint `fp` (md5 of gold answers).
Reads whatever cells are present, so it can run incrementally as jobs finish.
"""
import json, os, random

RES = os.environ.get("CTRL_PEX_RES", "/path/to/team_workdir/kvpress_results")   # canonical output root (override via env)
TASKS = ["passage_retrieval_en", "gov_report", "musique"]
VR, SH, PO, FLAT = "varrate_kr20", "varrate_shuffle_waterfill_kr20", "varrate_position_waterfill_kr20", "pca_kr20"
CONTRASTS = [  # (label, a_tag, b_tag): reported as a-b, + => a better
    ("VarRate - shuffle ", VR, SH),      # content-alignment over allocation shape (the load-bearing contrast)
    ("VarRate - position", VR, PO),      # content over recency+sink ("recency in disguise" null)
    ("VarRate - flat    ", VR, FLAT),    # the headline recovery
    ("shuffle - flat    ", SH, FLAT),    # "misaligned is WORSE than uniform" claim (main text :805)
    ("position - flat   ", PO, FLAT),    # caption's "both underperform flat" claim (falsified on Qwen passage)
]
CELLS = [(m, r, f"{RES}/ctrl_pex_{m.lower()}/{r}") for m in ("Llama", "Qwen") for r in ("aware", "agnostic")]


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
    print(f"{indent}{label:44s} meanΔ={m:+6.2f}  95%CI[{lo:+6.2f},{hi:+6.2f}]  n={len(diffs)}  -> {v}")


def main():
    print("=" * 100)
    print("Negative-controls paired-over-examples bootstrap (a - b; + => first named press better)")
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
