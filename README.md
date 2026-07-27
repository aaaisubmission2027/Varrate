# VarRate: Training-Free Variable-Rate KV Cache Compression for Long-Context LLMs

Research code and reproducibility package for the AAAI'27 submission *"VarRate: Training-Free
Variable-Rate KV Cache Compression for Long-Context LLMs."*

## TL;DR

Two dominant KV-cache compression families fail for opposite reasons: token selection (SnapKV)
evicts, so a stale importance signal is unrecoverable; uniform low-rank coding keeps every token
but spends rank blindly, so it collapses wherever a few tokens matter a lot. **VarRate** reuses
SnapKV's own attention-mass signal but *coarsens by salience* instead of evicting — every token
survives at a nonzero, water-filled rank. At a matched 20% KV budget it lands within 0.3–0.8
points of the uncompressed model on both Llama-3.1-8B and Qwen2.5-7B, and beats its own
uniform-rank ablation by +2.2/+17.5 points (p≤0.021). Under query-agnostic cache reuse — where
selection loses 11–15 points — VarRate degrades by only 3.5–5.5. Against KVzip, a method
purpose-built for that reuse regime, VarRate is accuracy-equivalent in 3 of 4 model×regime cells
at roughly ⅛ of KVzip's prefill cost.

## Repository structure

| path | what it is |
|---|---|
| [`src/`](src/) | the method, baselines, and analysis scripts (table below) |
| [`scripts/`](scripts/) | SLURM launchers for every experiment — main tables, ablations, robustness checks, NIAH/RULER long-context sweeps |
| [`results/FINAL_ABLATIONS/`](results/FINAL_ABLATIONS/) | **the verified, canonical result set** — every ablation behind the paper's review response, rerun in one pinned environment with committed JSONs + SLURM logs as evidence. Start at its [README](results/FINAL_ABLATIONS/README.md). |
| `results/` (other subdirs) | earlier result dumps behind the main paper tables (`llama_main/`, `qwen_main/`, `longbench16/`, `ablation/`, etc.) |
| [`kvpress/`](kvpress/) | the [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress) checkout the method is implemented against |

## Method (`src/`)

| file | role |
|---|---|
| `varrate_press.py` | **the method** — variable-rate codec: salience → water-filled per-token rank → all-head low-rank residual reconstruction (pre-RoPE) |
| `pca_press.py` | flat-rate (uniform-rank) low-rank codec baseline — isolates the allocation's contribution |
| `router_press.py` | per-head codec/selection router (a documented negative-result baseline) |
| `kivi_press.py` | KIVI quantization baseline, in-pipeline reproduction |
| `varrate_control_press.py` | negative controls — shuffle/position signal ablations |
| `varrate_fisher_press.py` | second-order Fisher-sensitivity signal (tests whether the salience heuristic generalizes) |
| `varrate_rank_press.py` / `varrate_trace_press.py` | basis-rank-cap sweep and per-token rank tracing instrumentation |
| `router_run.py` / `router_run_pex.py` | LongBench eval runners (per-task and per-example paired CIs, respectively) |
| `router_run_longctx.py` / `router_run_longctx_local.py` | RULER long-context runners |
| `niah_run.py` | needle-in-a-haystack harness (16K–128K, fixed needle set across lengths) |
| `latency_bench.py` | measured end-to-end wall-clock latency |
| `calibrate_pca.py` / `calibrate_router.py` | offline PCA basis calibration |
| `oracle_ablation.py` | oracle-rank ceiling harness (gold answer-span allocation) |
| `analyze_niah_scaling.py` / `analyze_niah_rank_trace.py` / `analyze_floor_phase.py` | significance testing and mechanism analysis for the NIAH and floor-ablation follow-ups |
| `merge_slice_results.py` | merges SLURM-time-limit-sliced result sets, with a fatal check on conflicting cells |
| `phase30_needle_recon.py` / `phase31_varrate_ppl.py` | per-token reconstruction-error analysis; WikiText-2 perplexity harness |

## Setup

1. Clone [KVPress](https://github.com/NVIDIA/kvpress) at commit `d689d7f` (pin matters), `pip
   install -e .`, and place `src/*.py` in `kvpress/evaluation/`.
2. Register the `pca` / `varrate` presses in the runner (`make_press` in `router_run.py`).
3. Pin the LongBench revision (`2e9ade51ebf45d98942056c0716234f9d5d257d5`) — every runner needs
   to load this exact snapshot, not just whatever is newest in your HF cache.
4. Calibrate the bases: `BASES_DIR=<your writable dir> bash scripts/calibrate.sh` →
   `pca_bases_{llama31,qwen,mistral}.pt` (git-ignored, >100 MB each). Then set
   `PCA_BASES=$BASES_DIR/pca_bases_<model>.pt` for the runners.
   Regenerated bases are not bit-identical to the canonical ones (fp16 + HF-snapshot differences
   fall within the calibration-robustness band in the appendix); use one basis consistently per
   experiment, and prefer the canonical `.pt` files if reproducing a specific committed number.

## Reproducing results

Run experiments via the SLURM scripts in `scripts/`. Each ablation under
`results/FINAL_ABLATIONS/<name>/` has its own README documenting the exact claim, the numbers,
and any caveats, plus a `Regenerating` section with the launcher command. The top-level
[`results/FINAL_ABLATIONS/README.md`](results/FINAL_ABLATIONS/README.md) is the audit trail:
what's verified, what changed from earlier drafts and why, and the canonical environment pins
used throughout.

## Models

`meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, with a third-model cross-check
on `Mistral-7B-Instruct-v0.2`.

## Notes

- PCA bases (`*.pt`, >100 MB) are git-ignored; regenerate with `calibrate_pca.py`.
- Decoding is greedy (deterministic); confidence intervals are over **examples** (n=200), so
  multiple seeds are not needed.
