# KV_compression — Salience-Guided Variable-Rate KV-Cache Coding

Research code and results for a KV-cache compression method: **variable-rate low-rank coding**, where each
token's rank budget is allocated by query-salience (SnapKV attention-mass) via water-filling.

## The idea
Low-rank KV codecs compress every token uniformly, blurring the few query-critical tokens ("needles") and
failing on retrieval. Token-selection (SnapKV) keeps needles exact but drops distributed context, hurting
summarization. **VarRate** allocates rank by salience — near-exact rank to query-attended tokens, low rank to
diffuse ones — recovering the codec's retrieval weakness while keeping its summarization edge. At matched
memory it **Pareto-dominates both** selection and flat-rate coding, on two model families.

## Method (`src/`)
| file | role |
|---|---|
| `varrate_press.py` | **the method** — variable-rate codec: salience → water-filled per-token rank → all-head low-rank residual reconstruction (pre-RoPE). Ablation knobs: `signal` (mass/random), `alloc` (waterfill/fixed). |
| `pca_press.py` | flat-rate (uniform-rank) low-rank codec baseline |
| `router_press.py` | per-head codec/selection router (a documented negative-result baseline) |
| `router_run.py` | single-model-load eval runner (LongBench, matched budget, per-example 95% CIs) |
| `calibrate_pca.py` | offline PCA basis calibration on pre-RoPE residuals |
| `oracle_ablation.py` | oracle-rank ceiling harness (gold answer-span allocation) |
| `phase30_needle_recon.py` | per-token needle reconstruction-error analysis |
| `phase31_varrate_ppl.py` | wikitext-2 perplexity harness (equal-budget) |

## Reproduce
1. Clone [KVPress](https://github.com/NVIDIA/kvpress), `pip install -e .`, and place `src/*.py` in `kvpress/evaluation/`.
2. Register `pca45` / `varrate` presses in the runner (`make_press` in `router_run.py`).
3. Calibrate the bases: `BASES_DIR=<your writable dir> bash scripts/calibrate.sh` → `pca_bases_{llama31,qwen,mistral}.pt`
   (git-ignored, >100 MB each — regenerate; add `v1`/`v2` for the §6 robustness variants). Output dir is overridable, so
   no machine-specific path is required. Then set `PCA_BASES=$BASES_DIR/pca_bases_<model>.pt` for the runners.
   Note: regenerated bases are not bit-identical to the paper's (fp16 + HF-snapshot differences → within the §6
   calibration band); use one basis consistently per experiment. Raw `calibrate_pca.py` still works for a single model.
4. Run the experiments via the SLURM scripts in `scripts/` (main tables, ablations, robustness, Qwen).

## Models
`meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`.

## Notes
- PCA bases (`*.pt`, >100 MB) are git-ignored; regenerate with `calibrate_pca.py`.
- Decoding is greedy (deterministic); confidence intervals are over **examples** (n=200), so multiple seeds are
  not needed — see the note in the paper/results.
