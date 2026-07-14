#!/usr/bin/env python3
"""Accuracy vs compression cost under query-agnostic reuse  ->  Figures/fig3.pdf
->  appears in the paper as FIGURE 4.

Data provenance (do not retype these by hand):
  x (prefill overhead %) : results/efficiency/efficiency_v3_llama.json, 16k block.
  y (query-agnostic acc) : section 16 / results/query_agnostic* -- 2-model, 3-task mean.

Built at final physical size (3.3in = \columnwidth) so \includegraphics does not rescale it.
Nimbus Sans (Helvetica metrics) to match the drawio figures; no mathtext (leaks DejaVu).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("FIG_OUT", "/path/to/team_workdir/varrate_figures")

#      name                 prefill%   agnostic acc.  kind
PTS = [
    ("KVzip",              372.2, 55.88, "kvzip"),
    ("VarRate (ours)",      44.0, 54.00, "ours"),
    ("flat (uniform rank)", 24.4, 32.26, "base"),
    ("Ada-KV",               6.3, 43.88, "base"),
    ("SnapKV",               2.0, 43.55, "base"),
    ("Expected Attn.",       7.3, 29.49, "base"),
]
FULL = 59.06                                            # uncompressed control
FRONTIER = [(2.0, 43.55), (6.3, 43.88), (44.0, 54.00), (372.2, 55.88)]
OURS, KVZIP, BASE, GUIDE = "#B4142A", "#2F4B99", "#98A2AC", "#C9CFD5"

plt.rcParams.update({
    "font.family": "Nimbus Sans",
    "font.size": 7, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.7, "axes.edgecolor": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "xtick.color": "#444444", "ytick.color": "#444444",
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(3.3, 2.5))
ax.grid(axis="y", lw=0.4, color="#EEEEEE", zorder=0)
ax.axhline(FULL, ls=(0, (3.5, 2.5)), lw=0.9, color="#777777", zorder=1)
ax.text(1.95, FULL + 0.6, "uncompressed", fontsize=6.4, color="#777777", va="bottom")
ax.plot(*zip(*FRONTIER), ls=(0, (2.5, 2)), lw=0.9, color=GUIDE, zorder=2)

for name, x, y, kind in PTS:
    if kind == "ours":
        ax.scatter(x, y, s=135, marker="*", color=OURS, zorder=6, ec="white", lw=0.7)
    elif kind == "kvzip":
        ax.scatter(x, y, s=40, marker="o", color=KVZIP, zorder=5, ec="white", lw=0.6)
    else:
        ax.scatter(x, y, s=26, marker="o", color=BASE, zorder=4, ec="white", lw=0.5)

ax.text(129, 56.4, "8× cheaper,  −1.9 pts", fontsize=6.4, color="#555555", ha="center")

LAB = {
    "KVzip":               ( 0, -11, "center", "top"),
    "VarRate (ours)":      ( 0, -13, "center", "top"),
    "flat (uniform rank)": ( 8,   1, "left",   "center"),
    "Ada-KV":              ( 8,   1, "left",   "center"),
    "SnapKV":              ( 6,  -8, "left",   "top"),
    "Expected Attn.":      ( 0, -10, "center", "top"),
}
for name, x, y, kind in PTS:
    dx, dy, ha, va = LAB[name]
    ax.annotate(name, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=6.6, ha=ha, va=va, zorder=7,
                color=OURS if kind == "ours" else (KVZIP if kind == "kvzip" else "#666666"),
                fontweight="bold" if kind == "ours" else "normal")

ax.set_xscale("log")
ax.set_xlim(1.7, 700)
ax.set_ylim(24.5, 62.5)
ax.set_xlabel("Prefill overhead (%)")
ax.set_ylabel("Query-agnostic accuracy")
ax.set_xticks([2, 5, 10, 25, 50, 100, 400])
ax.set_xticklabels(["2", "5", "10", "25", "50", "100", "400"])
ax.set_yticks([25, 30, 35, 40, 45, 50, 55, 60])
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig3.pdf")
fig.savefig(f"{OUT}/fig3_preview.png", dpi=220)
print(f"wrote {OUT}/fig3.pdf  (paper Figure 4)  |  VarRate 44.0 @ 54.00 vs KVzip 372.2 @ 55.88 -> "
      f"{372.2/44.0:.1f}x cheaper, {54.00-55.88:+.2f} pts")
