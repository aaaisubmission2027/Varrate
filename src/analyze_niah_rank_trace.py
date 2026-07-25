"""Mechanistic diagnostic for the NIAH 64K dip (review follow-up F3) -- canonical port of
the ablation branch src/analyze_niah_rank_trace.py, with the instrument changed because the original one
cannot detect what it was built to detect.

WHY THE INSTRUMENT CHANGED (audit F3-2):
  The question is "does the NEEDLE's allocated rank collapse at 64K?". The original answered it with
  the MEAN allocated rank of the decile the needle sits in. A needle is ~12 tokens; a decile at 64K is
  ~6,540 tokens, so the needle is 0.18% of the average. Even a total collapse of the needle's rank
  (300 -> the r_min=16 floor) moves that decile mean by 0.52 on ~300, i.e. 0.17% -- indistinguishable
  from noise. The diagnostic was structurally incapable of seeing the effect it was looking for:
      32K: needle = 0.368% of its decile  -> full collapse shifts the mean 0.35%
      64K: needle = 0.184% of its decile  -> full collapse shifts the mean 0.17%
     128K: needle = 0.092% of its decile  -> full collapse shifts the mean 0.09%
  niah_run.py (NIAH_LOG_RANKS=1) now tags each trace entry with the needle's fractional span, so this
  reports the rank of the NEEDLE'S OWN TOKENS against the rest of the document. Fractional (not
  absolute) indexing keeps it robust to the chat-template offset between context tokens and KV indices.

Other fixes:
  F3-3: the original printed the POOLED rank-salience correlation -- the exact statistic App. app:floor
        already identifies as a pooling artifact (~0.05) whose correct form is the WITHIN-PASS
        correlation. Both are reported, within-pass first.
  F3-4: the original printed numbers and asked the reader to eyeball whether a row "is a clear
        outlier". Because the same needle set is used at every length, needle-rank is PAIRED across
        lengths by (example, depth) -- so this runs a paired bootstrap CI on the cross-length
        difference instead of an eyeball.
  F3-5: the original torch.cat'd every trace into one tensor; at n=40 x 32 layers a 128K trace is
        ~1.5GB, so that materialises several GB at once. This streams entry by entry and keeps only
        scalars.

Usage:
  python analyze_niah_rank_trace.py <results_dir> --tag varrate_kr20 --lens 32768 65536 131072
"""
import argparse, json, os, random
import numpy as np
import torch
torch.set_num_threads(1)

BOOT = 20000


def needle_slice(n_tok, frac, pad_frac=0.002):
    """Map the needle's fractional span to an index window, with a small pad for tokenizer slop."""
    if not frac: return None
    i0 = max(0, int((frac[0] - pad_frac) * n_tok))
    i1 = min(n_tok, int((frac[1] + pad_frac) * n_tok) + 1)
    return (i0, i1) if i1 > i0 else None


def scan_length(path, rmin):
    """Stream a rank_log: per-entry needle vs non-needle rank, floor occupancy, correlations, deciles.
    Returns (per_example dict, aggregate dict). Never materialises the whole trace (audit F3-5)."""
    entries = torch.load(path, weights_only=False, map_location="cpu")
    per_ex, dec_sum, dec_cnt = {}, np.zeros(10), np.zeros(10)
    n_coded_tot = floored_tot = 0
    within = []
    pooled_r, pooled_s = [], []
    for e in entries:
        rvec, sal, coded = e["rvec"].numpy(), e["sal"].numpy(), e["coded"].numpy()
        n_tok = len(rvec)
        cidx = np.nonzero(coded)[0]
        if cidx.size == 0: continue
        rc = rvec[cidx]
        n_coded_tot += rc.size; floored_tot += int((rc <= rmin + 1e-3).sum())
        if rc.size > 2:                                                          # F3-3: within-pass correlation
            s = sal[cidx]
            if rc.std() > 0 and s.std() > 0: within.append(float(np.corrcoef(rc, s)[0, 1]))
        if len(pooled_r) < 400_000:                                              # bounded sample for the pooled stat
            pooled_r.append(rc[::max(1, rc.size // 500)]); pooled_s.append(sal[cidx][::max(1, rc.size // 500)])
        d = np.clip((cidx / max(1, n_tok - 1) * 10).astype(int), 0, 9)           # decile profile (kept for fig:decile)
        np.add.at(dec_sum, d, rc); np.add.at(dec_cnt, d, 1)
        sl = needle_slice(n_tok, e.get("needle_frac"))
        if sl:
            m = (cidx >= sl[0]) & (cidx < sl[1])
            if m.any():
                key = (int(e["example"]), int(e["depth"]))
                v = per_ex.setdefault(key, {"needle": [], "other": []})
                v["needle"].append(float(rc[m].mean()))
                v["other"].append(float(rc[~m].mean()))
    agg = {
        "n_entries": len(entries), "n_coded": int(n_coded_tot),
        "floored_pct": 100.0 * floored_tot / max(1, n_coded_tot),
        "decile": [float(dec_sum[i] / dec_cnt[i]) if dec_cnt[i] else float("nan") for i in range(10)],
        "within_pass_corr": (float(np.mean(within)), float(np.std(within)), len(within)) if within else (float("nan"),) * 3,
    }
    if pooled_r:
        pr, ps = np.concatenate(pooled_r), np.concatenate(pooled_s)
        agg["pooled_corr"] = float(np.corrcoef(pr, ps)[0, 1]) if pr.std() > 0 and ps.std() > 0 else float("nan")
    # average the per-(example,depth) values over layers
    ex = {k: (float(np.mean(v["needle"])), float(np.mean(v["other"]))) for k, v in per_ex.items()}
    return ex, agg


def boot_ci(vals, B=BOOT, seed=0):
    n = len(vals)
    if n == 0: return float("nan"), float("nan")
    rng = random.Random(seed)
    m = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--tag", default="varrate_kr20")
    ap.add_argument("--lens", type=int, nargs="+", default=[32768, 65536, 131072])
    ap.add_argument("--rmin", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # The headline statistics used to be printed and nothing more, so the committed JSON held only raw
    # per-example pairs and whoever read it later had to re-derive the numbers (or trust a log). Both
    # summaries below are persisted now -- same values, computed once, written where the result lives.
    per_L, agg_L, nvr_stats, paired = {}, {}, {}, []
    for L in args.lens:
        path = os.path.join(args.results_dir, f"rank_log_{args.tag}_{L}.pt")
        if not os.path.exists(path):
            print(f"[L={L}] MISSING: {path}"); continue
        ex, agg = scan_length(path, args.rmin)
        per_L[L], agg_L[L] = ex, agg
        wm, ws, wn = agg["within_pass_corr"]
        print(f"[L={L}] entries={agg['n_entries']}  coded={agg['n_coded']:,}  "
              f"floored(<={args.rmin})={agg['floored_pct']:.4f}%")
        print(f"        corr(rank,sal): WITHIN-PASS={wm:.3f}±{ws:.3f} (n={wn})  pooled={agg.get('pooled_corr', float('nan')):.3f}"
              f"   <- pooled is the artifact App.app:floor warns about")
        print("        decile mean rank: " + " ".join(f"{m:5.0f}" for m in agg["decile"]))
        if ex:
            nd = [v[0] for v in ex.values()]; ot = [v[1] for v in ex.values()]
            lo, hi = boot_ci([v[0] - v[1] for v in ex.values()])
            nvr_stats[L] = {"needle_mean": float(np.mean(nd)), "rest_mean": float(np.mean(ot)),
                            "delta": float(np.mean(nd) - np.mean(ot)), "ci95": [float(lo), float(hi)],
                            "n_needles": len(ex), "significant": not (lo <= 0 <= hi)}
            print(f"        NEEDLE rank={np.mean(nd):6.1f}  vs rest={np.mean(ot):6.1f}  "
                  f"Δ={np.mean(nd)-np.mean(ot):+6.1f} CI[{lo:+.1f},{hi:+.1f}]  (n={len(ex)} needle instances)")
        print()

    lens_ok = sorted(per_L)
    if len(lens_ok) >= 2:
        print("=== PAIRED cross-length comparison of the NEEDLE's own allocated rank ===")
        print("    (same needle set at every length -> paired by (example, depth); bootstrap CI over pairs)")
        base = lens_ok[0]
        for L in lens_ok[1:]:
            shared = sorted(set(per_L[base]) & set(per_L[L]))
            if not shared:
                print(f"    L={L} vs L={base}: no shared (example,depth) keys"); continue
            diffs = [per_L[L][k][0] - per_L[base][k][0] for k in shared]
            lo, hi = boot_ci(diffs)
            v = "n.s." if lo <= 0 <= hi else ("HIGHER" if lo > 0 else "LOWER")
            paired.append({"L": L, "base": base, "delta": float(np.mean(diffs)),
                           "ci95": [float(lo), float(hi)], "n_pairs": len(shared), "verdict": v})
            print(f"    needle rank  L={L:<7} vs L={base:<7}  Δ={np.mean(diffs):+7.1f}  CI[{lo:+7.1f},{hi:+7.1f}]  "
                  f"n={len(shared)} pairs  -> {v}")
        print("\n    A length whose NEEDLE rank is significantly lower is an allocation-side mechanism")
        print("    candidate. If needle rank tracks across lengths, the dip lives downstream of")
        print("    allocation (generation/decoding), which is itself a sharper statement than the")
        print("    paper's current fully-open 'mechanism not established'.")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump({"tag": args.tag, "rmin": args.rmin,
                   "agg": {str(k): v for k, v in agg_L.items()},
                   "needle_vs_rest_stats": {str(k): v for k, v in nvr_stats.items()},
                   "paired_cross_length": paired,
                   "needle_vs_rest": {str(k): {f"{a}_{b}": v for (a, b), v in ex.items()} for k, ex in per_L.items()}},
                  open(args.out, "w"), indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
