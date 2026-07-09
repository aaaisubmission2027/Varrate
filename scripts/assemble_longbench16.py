#!/usr/bin/env python3
"""Assemble the LongBench-16 table (Llama-3.1-8B @ KR20) from EXPLICIT, model-scoped sources.

WHY THIS EXISTS
---------------
An earlier version globbed `results/**/*.json` and let later-sorted files overwrite earlier ones. Because Qwen and
Mistral runs use the SAME (method, task) keys, their values silently replaced Llama's -- e.g. Mistral's
`kivi_k2v2/passage_retrieval_en = 73.09` overwrote Llama's `100.0`. 18 of 24 reused cells were corrupted.

Two safeguards here:
  1. every source file is listed explicitly, with the exact (tags, tasks) it is allowed to contribute;
  2. writing the same (tag, task) twice with a different value raises -- conflicts fail loudly instead of silently.

Run:  python scripts/assemble_longbench16.py [--write results/longbench16/README.md]
"""
import json, os, sys, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = {"full", "varrate_kr20", "pca_kr20", "snapkv_kr20"}
SEL  = {"pyramidkv_kr20", "adakv_kr20"}
KIVI = {"kivi_k2v2", "kivi_k4v4"}
ALL8 = CORE | SEL | KIVI

# (relative path, allowed tags, allowed tasks) -- Llama-3.1-8B ONLY. Nothing else may contribute.
SOURCES = [
    # --- the 3 tasks reused from the main tables (Llama) ---
    ("results/llama_main/passage.json",            CORE, {"passage_retrieval_en"}),
    ("results/llama_main/musique.json",            CORE, {"musique"}),
    ("results/llama_main/gov20.json",              {"varrate_kr20", "pca_kr20", "snapkv_kr20"}, {"gov_report"}),
    ("results/llama_main/gov15.json",              {"full"}, {"gov_report"}),          # `full` is rate-independent
    ("results/selection_extended/passage.json",    SEL, {"passage_retrieval_en"}),
    ("results/selection_extended/musique.json",    SEL, {"musique"}),
    ("results/selection_extended/gov.json",        {"pyramidkv_kr20"}, {"gov_report"}),
    ("results/selection_extended/gov_adakv.json",  {"adakv_kr20"}, {"gov_report"}),
    ("results/kivi/passage.json",                  KIVI, {"passage_retrieval_en"}),     # Llama (qwen_* files excluded)
    ("results/kivi/llama_musique_gov.json",        KIVI, {"musique", "gov_report"}),
    # --- the 13 tasks from the LongBench-16 run (Llama) ---
    ("results/longbench16/lb16_qmsum.json",        ALL8, {"qmsum"}),
    ("results/longbench16/lb16_multinews.json",    ALL8, {"multi_news"}),
    ("results/longbench16/lb16_med.json",          ALL8, {"narrativeqa", "qasper", "samsum"}),
    ("results/longbench16/lb16_qa.json",           ALL8, {"multifieldqa_en", "hotpotqa", "2wikimqa", "triviaqa"}),
    ("results/longbench16/lb16_syn.json",          ALL8, {"trec", "passage_count", "lcc", "repobench-p"}),
]

METHODS = [("full", "Full"), ("kivi_k2v2", "KIVI-2"), ("kivi_k4v4", "KIVI-4"), ("snapkv_kr20", "SnapKV"),
           ("pyramidkv_kr20", "PyramidKV"), ("adakv_kr20", "Ada-KV"), ("pca_kr20", "flat"), ("varrate_kr20", "VarRate")]
CATS = [("Single-doc QA", ["narrativeqa", "qasper", "multifieldqa_en"]),
        ("Multi-doc QA",  ["hotpotqa", "2wikimqa", "musique"]),
        ("Summarization", ["gov_report", "qmsum", "multi_news"]),
        ("Few-shot",      ["trec", "triviaqa", "samsum"]),
        ("Synthetic",     ["passage_count", "passage_retrieval_en"]),
        ("Code",          ["lcc", "repobench-p"])]
TASKS = [t for _, ts in CATS for t in ts]


def collect():
    cell, prov = {}, {}
    for rel, tags, tasks in SOURCES:
        path = os.path.join(ROOT, rel)
        with open(path) as fh:
            obj = json.load(fh)
        for tag, tv in obj.items():
            if tag not in tags or not isinstance(tv, dict):
                continue
            for task, m in tv.items():
                if task not in tasks:
                    continue
                v = m["mean"] if isinstance(m, dict) else m
                key = (tag, task)
                if key in cell and abs(cell[key] - v) > 1e-6:
                    raise SystemExit(f"CONFLICT for {key}: {cell[key]} ({prov[key]}) vs {v} ({rel})")
                cell[key] = float(v); prov[key] = rel
    missing = [(m, t) for m, _ in METHODS for t in TASKS if (m, t) not in cell]
    if missing:
        raise SystemExit(f"MISSING {len(missing)} cells: {missing[:8]}")
    return cell


def render(cell):
    g = lambda m, t: cell[(m, t)]
    out = ["# LongBench-16 — Llama-3.1-8B @ KR20 (keep 20%)", "",
           "Assembled by `scripts/assemble_longbench16.py` from explicit, model-scoped sources "
           "(no globbing; duplicate keys raise).", "",
           "| method | " + " | ".join(c for c, _ in CATS) + " | **AVG-16** |",
           "|" + "---|" * (len(CATS) + 2)]
    rank = []
    for tag, nm in METHODS:
        cells = [f"{sum(g(tag, t) for t in ts)/len(ts):.1f}" for _, ts in CATS]
        avg = sum(g(tag, t) for t in TASKS) / 16
        rank.append((nm, avg))
        out.append(f"| {nm} | " + " | ".join(cells) + f" | **{avg:.2f}** |")
    out += ["", "## Per-task grid", "", "| method | " + " | ".join(TASKS) + " |", "|" + "---|" * (len(TASKS) + 1)]
    for tag, nm in METHODS:
        out.append(f"| {nm} | " + " | ".join(f"{g(tag,t):.1f}" for t in TASKS) + " |")
    out += ["", "## Compressors ranked by 16-task average", ""]
    for nm, a in sorted([r for r in rank if r[0] != "Full"], key=lambda x: -x[1]):
        out.append(f"- {nm}: {a:.2f}")
    out.append(f"\n(Full ceiling = {dict(rank)['Full']:.2f})")
    return "\n".join(out) + "\n", rank


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--write"); a = ap.parse_args()
    cell = collect()
    md, rank = render(cell)
    print(md)
    if a.write:
        with open(os.path.join(ROOT, a.write), "w") as fh:
            fh.write(md)
        print(f"wrote {a.write}", file=sys.stderr)
