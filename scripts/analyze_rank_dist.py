"""Rank-allocation diagnostics for the floor ablation (tab:rmin, tab:aggfloor, fig:decile, and the
"0.0% at the floor" claims of App. app:floor).

Canonical port of the ablation branch scripts/analyze_rank_dist.py, extended per the floor audit:
  #7: adds the WITHIN-PASS rank-salience correlation (mean +- sd over per-entry Pearson r) -- the paper
      flags the pooled correlation (~0.05) as a pooling artifact and names the within-pass statistic as
      the correct follow-up, but the original analyzer only computed the pooled one.
  #8: prints the floor occupancy at full precision alongside the rounded figure -- by min-max
      normalization the minimum-salience token of EVERY pass sits exactly at the floor, so the true
      fraction is small-but-nonzero (~1/n_coded per pass); "0.0%" is a rounding.

Loads rank_log_<tag>_<task>.pt files dumped by router_run_pex.py (RUN_LOG_RANKS=1; VarRateTracePress).
Each .pt is a list of per-(layer, forward-pass) dicts {"layer": int, "rvec": FloatTensor[L],
"sal": FloatTensor[L], "coded": BoolTensor[L]} -- byte-compatible with the bfxa dumps.

Usage: python analyze_rank_dist.py <results_dir> [--base-tag varrate_kr20] [--rmin0-tag varrate_rmin0_kr20]
Reports, per task:
  1. fraction of CODED tokens at the floor (<= rmin + eps), full precision + rounded
  2. rank by position decile (the fig:decile profile) + floor multiples (the "10-45x" claim)
  3. pooled AND within-pass rank-salience correlation
  4. overlaid histogram PNG: default vs rmin=0 rank distributions
"""
import argparse, os, random
import torch
torch.set_num_threads(1)                                                          # avoid thread-spawn thrash across thousands of tiny per-entry ops
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS = ["passage_retrieval_en", "gov_report", "musique"]
MAX_ENTRIES = 300                                                                  # subsample (layer, example) entries -- full logs are ~6400 entries/file;
                                                                                    # 300 entries is already hundreds of thousands of tokens, plenty for stable stats


def load_log(path):
    entries = torch.load(path, weights_only=False)
    if len(entries) > MAX_ENTRIES:
        entries = random.Random(0).sample(entries, MAX_ENTRIES)
    rvec = torch.cat([e["rvec"][e["coded"]] for e in entries])
    sal = torch.cat([e["sal"][e["coded"]] for e in entries])
    pos_frac = torch.cat([torch.nonzero(e["coded"]).squeeze(-1).float() / max(1, e["coded"].numel() - 1) for e in entries])
    within = [np.corrcoef(e["rvec"][e["coded"]].numpy(), e["sal"][e["coded"]].numpy())[0, 1]     # AUDIT #7: per-pass r,
              for e in entries if e["coded"].sum() > 2]                                          # the paper's named follow-up
    return rvec.numpy(), sal.numpy(), pos_frac.numpy(), np.array(within)


def report(rvec, sal, pos, within, rmin, tag, task):
    floored = (rvec <= rmin + 1e-3).mean()
    print(f"  [{tag}/{task}] n_coded={len(rvec)}  floored(<=rmin={rmin})={floored:.4%} (rounds to {floored:.1%}; "
          f"NOTE: the min-salience token of every pass sits AT the floor by min-max construction)")
    print(f"      mean_rank={rvec.mean():.1f}  corr(rank,sal): pooled={np.corrcoef(rvec, sal)[0, 1]:.3f}  "
          f"WITHIN-PASS={within.mean():.3f}±{within.std():.3f} (n={len(within)} passes)")
    deciles = np.clip((pos * 10).astype(int), 0, 9)
    means = [rvec[deciles == d].mean() if (deciles == d).any() else float("nan") for d in range(10)]
    print(f"      rank by position-decile (0=start..9=end): " + " ".join(f"{m:.0f}" for m in means))
    if rmin > 0:
        print(f"      decile means as multiples of the rmin={rmin} floor: " + " ".join(f"{m/rmin:.0f}x" for m in means))
    return floored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--base-tag", default="varrate_kr20")
    ap.add_argument("--rmin0-tag", default="varrate_rmin0_kr20")
    ap.add_argument("--rmin", type=int, default=16)
    ap.add_argument("--out", default=None, help="PNG output path (default: <results_dir>/rank_dist.png)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.results_dir, "rank_dist.png")

    fig, axes = plt.subplots(1, len(TASKS), figsize=(5 * len(TASKS), 4), sharey=True)
    for ax, task in zip(axes, TASKS):
        base_path = os.path.join(args.results_dir, f"rank_log_{args.base_tag}_{task}.pt")
        r0_path = os.path.join(args.results_dir, f"rank_log_{args.rmin0_tag}_{task}.pt")
        if os.path.exists(base_path):
            rvec, sal, pos, within = load_log(base_path)
            report(rvec, sal, pos, within, args.rmin, args.base_tag, task)
            ax.hist(rvec, bins=40, alpha=0.6, label=f"rmin={args.rmin} (default)", density=True)
        if os.path.exists(r0_path):
            rvec0, sal0, pos0, within0 = load_log(r0_path)
            report(rvec0, sal0, pos0, within0, 0, args.rmin0_tag, task)
            ax.hist(rvec0, bins=40, alpha=0.6, label="rmin=0 (unification)", density=True)
        ax.set_title(task); ax.set_xlabel("allocated rank"); ax.legend(fontsize=8)
    axes[0].set_ylabel("density")
    fig.tight_layout(); fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
