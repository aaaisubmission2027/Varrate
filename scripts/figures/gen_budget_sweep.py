#!/usr/bin/env python3
"""Budget sweep vs Palu  ->  Figures/fig4.pdf  ->  appears in the paper as FIGURE 3.

Data provenance (do not retype these by hand):
  curves : section 12 (Palu budget curve, Llama-3.1, n=200).
           NOTE results/palu_curve/README.md has known transcription errors -- use section 12.
  Full   : results/longbench16/README.md 'Full' row -> passage 100.0, musique 32.8, gov_report 35.4.

Built at final physical size (7.0in = \textwidth) so \includegraphics does not rescale it and
shrink the type. Nimbus Sans (Helvetica metrics) to match the drawio figures; no mathtext (leaks DejaVu).
The legend is a shared figure-level legend to the RIGHT of the panels, in a reserved right margin
outside the axes: this avoids the in-axes collision with Palu's climb in the GovReport panel while
letting the three panels use the full figure height (total height 1.5in vs 1.95in for the below-legend
layout, saving vertical space in the paper).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = os.environ.get("FIG_OUT", "/path/to/team_workdir/varrate_figures")

X = [20, 30, 50, 70]                                   # % of KV cache kept
#         title              VarRate                   Palu                    flat (uniform rank)      Full   ylim      yticks
PANELS = [
    ("passage retrieval", [99.5, 99.5, 99.5, 99.5], [0.4, 0.0, 82.5, 97.0], [87.5, 99.0, 99.5, 99.5], 100.0, (-5, 112), [0, 20, 40, 60, 80, 100]),
    ("MuSiQue",           [32.0, 33.2, 33.6, 34.3], [0.7, 0.5, 21.0, 25.3], [30.9, 31.7, 34.0, 34.3],  32.8, (-2, 39),  [0, 10, 20, 30]),
    ("GovReport",         [30.4, 32.7, 34.5, 34.5], [3.4, 3.2, 21.0, 33.1], [30.1, 32.6, 34.4, 34.5],  35.4, (-2, 39),  [0, 10, 20, 30]),
]
OURS, PALU, FLAT, FULL = "#B40426", "#3B4CC0", "#9AA5B1", "#555555"
GRID, BAND = "#E2E2E2", "#F5D9DC"

plt.rcParams.update({
    "font.family": "Nimbus Sans",
    "font.size": 7, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": "#000000",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42,
})
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.5))

for ax, (title, vr, palu, flat, full, ylim, yticks) in zip(axes, PANELS):
    ax.axvspan(15, 25, color=BAND, zorder=0, lw=0)     # VarRate's operating regime (keep 15-25%)
    ax.grid(axis="y", lw=0.35, color=GRID, zorder=1)
    ax.set_axisbelow(True)
    ax.axhline(full, ls=(0, (4, 2.5)), lw=0.9, color=FULL, zorder=2)
    ax.plot(X, flat, "-s", color=FLAT, lw=1.1, ms=3.6, zorder=3)
    ax.plot(X, palu, "-^", color=PALU, lw=1.1, ms=3.8, zorder=4)
    ax.plot(X, vr,   "-o", color=OURS, lw=1.5, ms=4.0, zorder=5)
    ax.set_xlim(16, 74)
    ax.set_ylim(*ylim)
    ax.set_xticks(X)
    ax.set_yticks(yticks)
    ax.set_title(title, pad=4)
    ax.set_xlabel("KV cache kept (%)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

axes[0].set_ylabel("score")
axes[0].text(20.5, 34, "our regime", fontsize=5.5, color=OURS, ha="center", va="center", rotation=90)  # vertical: fits the narrow keep-15-25% band

handles = [
    Line2D([], [], color=OURS, marker="o", lw=1.5, ms=4.0, label="VarRate (ours)"),
    Line2D([], [], color=PALU, marker="^", lw=1.1, ms=3.8, label="Palu"),
    Line2D([], [], color=FLAT, marker="s", lw=1.1, ms=3.6, label="flat (uniform rank)"),
    Line2D([], [], color=FULL, ls=(0, (4, 2.5)), lw=0.9, label="Full (uncompressed)"),
]
fig.legend(handles=handles, loc="center left", ncol=1, frameon=False, fontsize=7,
           bbox_to_anchor=(0.805, 0.5), labelspacing=0.95, handlelength=2.1, handletextpad=0.5)

fig.tight_layout(pad=0.35)
fig.subplots_adjust(right=0.80, bottom=0.26, top=0.88, wspace=0.28)   # reserve right margin for the side legend
fig.savefig(f"{OUT}/fig4.pdf")
fig.savefig(f"{OUT}/fig4_preview.png", dpi=220)
print(f"wrote {OUT}/fig4.pdf  (paper Figure 3: budget sweep vs Palu)")
