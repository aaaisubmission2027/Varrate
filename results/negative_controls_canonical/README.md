# Negative controls (your ablation 2) — canonical rerun

Llama-3.1-8B-Instruct + Qwen2.5-7B-Instruct, KR20, both regimes, n=200/task, pinned LongBench
`2e9ade51`, canonical bases. Controls: `shuffle` (salience values permuted across tokens) and
`position` (salience replaced by position), against the method and the flat `pca` codec.
Significance: `scripts/significance_ctrl_pex.py` (paired-over-examples bootstrap).

## The cleanest result: breaking salience collapses VarRate exactly to flat

| Llama aware, pooled over 3 tasks | meanΔ | 95% CI | verdict |
|---|---|---|---|
| shuffle − flat | +0.50 | [−1.09, +2.13] | **TIE** |
| position − flat | −0.77 | [−2.51, +0.98] | **TIE** |

Both controls are *statistically indistinguishable from the flat codec*. That is stronger than "the
controls are worse": it says salience is the entire source of VarRate's advantage, with nothing left
over once you scramble it.

## VarRate beats both controls — but the magnitude is model-dependent

| Llama aware | meanΔ | 95% CI | verdict |
|---|---|---|---|
| VarRate − shuffle, passage | +9.00 | [+5.00, +13.50] | sig. better |
| VarRate − shuffle, gov_report | +1.50 | [+0.95, +2.04] | sig. better |
| VarRate − shuffle, musique | +1.41 | [−2.37, +5.17] | **tie** |
| **VarRate − shuffle, POOLED** | **+3.97** | [+2.13, +5.94] | sig. better |
| VarRate − position, passage | +13.50 | [+9.00, +18.50] | sig. better |
| VarRate − position, gov_report | +0.72 | [+0.15, +1.28] | sig. better |
| VarRate − position, musique | +1.49 | [−2.51, +5.53] | **tie** |
| **VarRate − position, POOLED** | **+5.24** | [+3.15, +7.43] | sig. better |
| VarRate − flat, POOLED | +4.47 | [+2.60, +6.46] | sig. better |

## ⚠️ Do not quote the Qwen numbers as if they were general

Qwen/aware raw per-task deltas are much larger — mean **+19.5** vs shuffle and **+12.3** vs position
(from `varrate 100.0/31.11/28.68` against `shuffle 63.5/27.59/10.16` and `position 89.0/26.5/7.53`).
Llama's pooled effect is roughly **4× smaller** (+3.97 / +5.24), and **musique ties on Llama for both
controls**. The direction of the claim holds in every pooled cell; the magnitude does not transfer
between models, and "every task significant" is true for Qwen but **false for Llama**.

Musique being the weak task is not surprising — it is the multi-hop reasoning set, where a
salience-guided codec has the least concentrated signal to exploit.

## Files

`{llama,qwen}/{agnostic,aware}/pex_*.json` + `results.json`.
