"""Floor phase-boundary search (review follow-up F5) -- canonical port of the ablation branch
src/analyze_floor_phase.py, restructured around a closed-form prediction instead of a blind scan.

THE THRESHOLD IS DERIVABLE, NOT JUST MEASURABLE.
waterfill() saturates every coded token at the floor exactly when  B <= n_coded * r_min
(code/varrate_press.py: `if B <= n * rmin: return torch.full(..., rmin)`), and the budget is
    B = D * (kappa * L - n_ref),   n_ref = ceil(L/stride) + recent-not-already-ref,
    n_coded = L - n_ref,           D = 2 * G * d_h = 2048 on Llama-3.1-8B, r_min = 16, stride = 16.
Solving B <= n_coded * r_min for kappa gives the budget below which the floor is fully binding:
        kappa* = (n_coded * r_min / D + n_ref) / L      ->  7.7% at L=8K, 7.4% at 13K, 7.0% as L->inf.
Everything already measured agrees: KR20/15/10 sit at 0.007-0.011% occupancy (slack), and a KR5
smoke read 100% (saturated). So the boundary is bracketed in (5%, 10%) and predicted at ~7%.

That changes what the experiment is for: not "scan decades and see", but "test a closed-form
prediction". This analyzer therefore prints, per budget, the PREDICTED occupancy regime next to the
measured one and reports whether the prediction held -- which is a far stronger claim for the paper
than an empirical scan ("the floor is slack down to kappa~7%, where the water-filling budget falls
below n_coded * r_min, verified") .

Two further fixes vs the original:
  * it torch.cat'd every trace into one tensor (~2.8GB per budget at 3 tasks x 200 examples x 32
    layers); this streams entry by entry and keeps only counters.
  * its 1% "binding" flag was unexplained. The CONSTRUCTION BASELINE is ~0.007-0.011%: because
    salience is min-max normalised per pass, the least-salient coded token of every pass lands exactly
    at the floor even when the floor is entirely slack. That baseline is printed alongside, so
    "binding" is interpretable rather than asserted.

Usage:
  python analyze_floor_phase.py --rmin 16 --point 0.08=/path/kr8 --point 0.07=/path/kr7 ...
"""
import argparse, json, math, os
# torch is imported lazily inside scan(): predicted_kappa_star() is pure arithmetic, and importing
# torch at module level made the closed-form check unusable anywhere light (it stalls for minutes on
# a cold shared filesystem). Keeping the derivation torch-free lets it be checked instantly.

TASKS = ["passage_retrieval_en", "gov_report", "musique"]
D_MODEL = 2048          # 2 * n_kv * d_h on Llama-3.1-8B
STRIDE, RECENT = 16, 64


def predicted_kappa_star(L, rmin, D=D_MODEL, stride=STRIDE, recent=RECENT):
    """Budget below which waterfill saturates EVERY coded token at the floor."""
    n_ref = math.ceil(L / stride) + (recent - recent // stride)
    n_coded = L - n_ref
    return (n_coded * rmin / D + n_ref) / L


def scan(results_dir, tag, rmin):
    """Stream the rank logs for one budget; return occupancy counters + observed context lengths."""
    import numpy as np, torch                                    # lazy: keeps the derivation torch-free
    torch.set_num_threads(1)
    n_cod = n_floor = 0
    ranks_sum = 0.0
    rmins, lens = [], []
    found = False
    for task in TASKS:
        path = os.path.join(results_dir, f"rank_log_{tag}_{task}.pt")
        if not os.path.exists(path): continue
        found = True
        for e in torch.load(path, weights_only=False, map_location="cpu"):
            rv, cd = e["rvec"].numpy(), e["coded"].numpy()
            rc = rv[cd]
            if rc.size == 0: continue
            n_cod += rc.size
            n_floor += int((rc <= rmin + 1e-3).sum())
            ranks_sum += float(rc.sum())
            rmins.append(float(rc.min())); lens.append(int(rv.size))
    if not found: return None
    return {"n_coded": n_cod, "floored_pct": 100.0 * n_floor / max(1, n_cod),
            "mean_rank": ranks_sum / max(1, n_cod), "min_rank": min(rmins) if rmins else float("nan"),
            "mean_L": float(np.mean(lens)) if lens else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", action="append", required=True, help="KR=DIR, e.g. 0.07=/path/kr7")
    ap.add_argument("--rmin", type=int, default=16)
    ap.add_argument("--baseline-pct", type=float, default=0.011,
                    help="construction-floor occupancy when the floor is fully slack (measured 0.007-0.011%%)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pts = []
    for p in args.point:
        kr_s, d = p.split("=", 1); kr = float(kr_s)
        pts.append((kr, d, f"varrate_kr{int(round(kr * 100))}"))
    pts.sort(key=lambda t: -t[0])

    print(f"{'KR':>6} {'tag':<16} {'n_coded':>12} {'floored%':>10} {'mean_rank':>10} {'min':>6} "
          f"{'meanL':>7} {'KR* pred':>9}  regime  prediction")
    rows, agree, tested, agree_pre = [], 0, 0, 0
    for kr, d, tag in pts:
        s = scan(d, tag, args.rmin)
        if s is None:
            print(f"{kr:>6.3f} {tag:<16} MISSING (no rank_log_{tag}_*.pt in {d})"); continue
        ks = predicted_kappa_star(s["mean_L"], args.rmin) if s["mean_L"] == s["mean_L"] else float("nan")
        # kappa* predicts FULL SATURATION -- waterfill returning full(rmin) for EVERY coded token --
        # not merely "some tokens at the floor". Those are different phenomena and conflating them
        # mislabels the budgets just above the threshold: water-filling clamps the least-salient
        # tokens at rmin long before it saturates, so partial occupancy RISES as kappa approaches
        # kappa* from above (measured: 0.011% baseline -> 0.323% at KR9 -> 1.252% at KR8) and only
        # then jumps to exactly 100%. Test saturation, and report partial occupancy as the onset.
        # TWO verdicts are reported, deliberately. The >1%-occupancy rule was chosen BEFORE any of
        # these budgets were run, so it is the pre-registered test and is reported as such even though
        # the saturation test below is the better-posed one. Changing a criterion after seeing the
        # data is exactly the move that should be visible rather than silent, so both are printed.
        pred_sat = kr <= ks
        obs_sat = s["floored_pct"] > 99.0 and abs(s["mean_rank"] - args.rmin) < 0.5
        obs_pre = s["floored_pct"] > 1.0                          # pre-registered rule
        ok = (pred_sat == obs_sat); tested += 1; agree += int(ok)
        ok_pre = (pred_sat == obs_pre); agree_pre += int(ok_pre)
        if obs_sat:                     regime = "SATURATED"
        elif s["floored_pct"] > 10 * args.baseline_pct: regime = "onset    "
        else:                           regime = "slack    "
        rows.append({"kr": kr, "tag": tag, **s, "kappa_star_pred": ks,
                     "predicted_saturated": bool(pred_sat), "observed_saturated": bool(obs_sat),
                     "regime": regime.strip(), "prediction_held": bool(ok),
                     "observed_binding_prereg": bool(obs_pre), "prediction_held_prereg": bool(ok_pre)})
        print(f"{kr:>6.3f} {tag:<16} {s['n_coded']:>12,} {s['floored_pct']:>9.3f}% {s['mean_rank']:>10.1f} "
              f"{s['min_rank']:>6.0f} {s['mean_L']:>7.0f} {100*ks:>8.2f}%  "
              f"{regime}  sat:{'held' if ok else 'MISS'}  prereg:{'held' if ok_pre else 'MISS'}")
    print(f"\n  construction baseline (floor fully slack): ~{args.baseline_pct}% -- the least-salient coded")
    print( "  token of every pass sits exactly at the floor because salience is min-max normalised per")
    print( "  pass, so a nonzero-but-tiny occupancy is NOT the floor doing work. 'BINDING' uses >1%,")
    print(f"  which is ~100x that baseline.")
    if tested:
        print(f"\n  BOTH verdicts, as run:")
        print(f"    pre-registered (>1% occupancy = binding, fixed before the sweep): held at {agree_pre}/{tested}")
        print(f"    saturation     (100% occupancy AND mean_rank == r_min)          : held at {agree}/{tested}")
        print(f"    The formula predicts FULL saturation, so the second is the better-posed test -- but it")
        print(f"    was written after seeing the data, so the first is reported alongside it.")
        bind = [r["kr"] for r in rows if r["observed_saturated"]]
        slack = [r["kr"] for r in rows if not r["observed_saturated"]]
        if bind and slack:
            print(f"  boundary bracketed: NOT saturated at KR={min(slack):.3f}, fully saturated from KR={max(bind):.3f}")
            print(f"  -> report as: 'the floor is slack down to kappa~{min(slack):.2f} and becomes active below it,")
            print(f"     which is where the water-filling budget D(kappa L - n_ref) falls below n_coded * r_min'")
        elif slack:
            print(f"  no saturation observed at any budget tested (lowest KR={min(slack):.3f})")
        else:
            print(f"  saturated at every budget tested (highest KR={max(bind):.3f}) -- sweep upward to bracket it")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump({"rmin": args.rmin, "baseline_pct": args.baseline_pct, "points": rows}, open(args.out, "w"), indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
