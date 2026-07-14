# Paper figures — sources and regeneration

These are the sources for every figure in the AAAI-27 submission. They were previously
untracked and one generator was lost and had to be reconstructed from the PDF; keep them here.

## ⚠️ File names do NOT match float numbers

LaTeX numbers floats by **source order**, and §4 was reordered (Query-Agnostic now precedes
Cost), so two figures swapped numbers while keeping their file names:

| source | Overleaf file | appears in the paper as | content |
|---|---|---|---|
| `VarRate_Fig1.drawio` | `Figures/fig1.pdf` | Figure 1 | teaser |
| `VarRate_Fig2.drawio` | `Figures/fig2.pdf` | Figure 2 | method pipeline |
| `gen_budget_sweep.py` | `Figures/fig4.pdf` | **Figure 3** ← | budget sweep vs Palu |
| `gen_pareto.py` | `Figures/fig3.pdf` | **Figure 4** ← | accuracy vs cost, query-agnostic |
| (the branch author) | `Figures/fig5-7.pdf` | supplementary | NIAH / RULER |

**Always cite floats with `\ref{}`; never hard-code a number.** One place still does:
`TechnicalAppendix.tex:353` says *"the main paper's budget sweep against Palu (its Figure 2)"* —
that is wrong (Figure 2 is the pipeline; the sweep is Figure 3). It should be `\ref{fig:budget}`.

## Data provenance — never retype numbers by hand

- **`gen_budget_sweep.py`** — curves from §12 (Palu budget curve, Llama-3.1, n=200).
  Full/uncompressed baselines from `results/longbench16/README.md` `Full` row:
  passage 100.0, musique 32.8, gov_report 35.4.
  ⚠️ `results/palu_curve/README.md` has **known transcription errors** — use §12, not that file.
- **`gen_pareto.py`** — x (prefill overhead) from `results/efficiency/efficiency_v3_llama.json`
  (16k block); y (query-agnostic accuracy) from §16, 2-model 3-task mean.

## Regenerate

```bash
pip install matplotlib pymupdf
FIG_OUT=/path/to/out python scripts/figures/gen_budget_sweep.py   # -> $FIG_OUT/fig4.pdf
FIG_OUT=/path/to/out python scripts/figures/gen_pareto.py         # -> $FIG_OUT/fig3.pdf
# then copy fig3.pdf / fig4.pdf into the Overleaf project's Figures/
```

Figures 1 and 2 are drawn in [draw.io](https://app.diagrams.net): open the `.drawio` file,
edit, then **File → Export as → PDF** with *Crop* enabled.

## Conventions (why the figures look the way they do)

- **Font: Nimbus Sans** (Helvetica metrics), to match the drawio figures. Do **not** use matplotlib
  mathtext — it silently falls back to DejaVu and the figure ends up with two fonts.
- **Build at final physical size** — `\columnwidth` = 3.3in, `\textwidth` = 7.0in — and include with
  `width=\columnwidth` / `width=\textwidth`. If the PDF is built larger and then rescaled by
  `\includegraphics`, the type shrinks below the AAAI minimum.
- The budget-sweep legend is a **shared figure-level legend below the panels**. Inside the axes it
  collided with Palu's climb in the GovReport panel, and no panel has a free region large enough for
  a 4-entry legend. Keep the total figure height at 1.95in — the paper is tight on pages.
