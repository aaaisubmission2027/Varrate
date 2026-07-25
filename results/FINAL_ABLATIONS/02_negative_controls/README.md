# Negative controls (your ablation 2) — canonical rerun

Llama-3.1-8B-Instruct + Qwen2.5-7B-Instruct, KR20, both regimes, n=200/task, pinned LongBench
`2e9ade51`, canonical bases. Controls: `shuffle` (salience values permuted across tokens) and
`position` (salience replaced by position), against the method and the flat `pca` codec.
Significance: `scripts/significance_ctrl_pex.py` (paired-over-examples bootstrap).

## VarRate beats both controls in every cell — magnitude varies ~8×

| cell | VarRate − shuffle | VarRate − position | VarRate − flat |
|---|---|---|---|
| Llama aware | +3.97 [+2.13, +5.94] | +5.24 [+3.15, +7.43] | +4.47 [+2.60, +6.46] |
| Llama agnostic | +10.19 [+7.35, +13.09] | +12.46 [+9.29, +15.65] | +14.85 [+11.61, +18.06] |
| Qwen aware | +19.51 [+16.62, +22.55] | +12.25 [+10.09, +14.59] | +15.64 [+13.00, +18.39] |
| Qwen agnostic | +31.38 [+27.94, +34.95] | +32.35 [+28.82, +35.97] | +26.52 [+23.17, +29.98] |

All 12 pooled comparisons are significant. **The direction of the claim is robust; the magnitude is
not** — it spans +3.97 (Llama aware) to +32.35 (Qwen agnostic). The commonly quoted "+19.5 shuffle /
+12.3 position" is precisely the **Qwen aware** cell and is ~5× the weakest cell. Quote a cell, or
quote the range; do not quote one cell as the result.

## ⚠️ The controls are NOT equivalent to the flat codec in general

A tempting reading — "breaking salience collapses VarRate exactly onto flat PCA" — holds in **one
cell only** and fails in the other three, in *both* directions:

| cell | shuffle − flat | position − flat |
|---|---|---|
| **Llama aware** | +0.50 [−1.09, +2.13] **tie** | −0.77 [−2.51, +0.98] **tie** |
| Llama agnostic | **+4.66** [+1.96, +7.38] sig. BETTER | +2.39 [−0.44, +5.22] tie |
| Qwen aware | **−3.87** [−6.10, −1.64] sig. WORSE | **+3.39** [+0.82, +5.98] sig. BETTER |
| Qwen agnostic | **−4.86** [−7.36, −2.54] sig. WORSE | **−5.83** [−8.58, −3.16] sig. WORSE |

On Llama-agnostic a *shuffled* salience map still beats flat PCA; on Qwen both controls land
significantly below flat. So a destroyed salience signal is not simply "flat" — it can be better or
worse than flat depending on model and regime. The defensible claim is the one above: VarRate beats
both controls everywhere. Equivalence-to-flat is a Llama-aware coincidence.

## musique: weak on Llama, strongest on Qwen

| musique | VarRate − shuffle | VarRate − position |
|---|---|---|
| Llama aware | +1.41 **tie** | +1.49 **tie** |
| Llama agnostic | +0.70 **tie** | −1.62 **tie** |
| Qwen aware | **+18.52** sig. | **+21.15** sig. |
| Qwen agnostic | **+19.14** sig. | **+18.71** sig. |

musique ties on **both** Llama regimes and is the **largest** effect on both Qwen regimes. This is a
model difference, not a property of multi-hop reasoning: whatever makes salience uninformative for
musique is specific to Llama-3.1-8B here. "Every task significant" is true for Qwen, false for Llama.

## Files

`{llama,qwen}/{agnostic,aware}/pex_*.json` + `results.json`.

## Logs

SLURM job → what it did:

- `20433053 ctrl_smoke`
- `20433500 ctrl_ll_canon`
- `20433501 ctrl_qw_canon`

Raw `.out`/`.err` in `logs/`. Full canonical-env pins (LongBench rev, basis path, kvpress
sha) are printed at the top of each `.out`.
