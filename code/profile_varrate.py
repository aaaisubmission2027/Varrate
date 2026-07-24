"""Where does VarRate's +44.6% prefill overhead actually go?

Turns the claim "it's fp32/unfused implementation overhead, not a FLOP floor" into a measured per-stage breakdown.
Stages are timed with CUDA events inside compress() (VarRatePress.prof=True), summed over all 32 layers.

Also reports the analytic FLOP cost of the two PCA matmuls, so we can say what fraction of prefill is *inherent*.
"""
import os, sys, glob, json, time, torch
import pandas as pd
from transformers import pipeline
from varrate_press import VarRatePress

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
PCA_BASES = os.environ.get("PCA_BASES", "/path/to/team_workdir/pca_bases_llama31.pt")
L_TARGET = int(os.environ.get("CTX", "16384"))
KR = float(os.environ.get("KR", "0.20"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "/path/to/team_workdir/kvpress_results/profile_varrate"
os.makedirs(OUT, exist_ok=True)

pipe = pipeline("kv-press-text-generation", model=MODEL, model_kwargs={}, trust_remote_code=True, device_map="auto")
pipe.model.eval()
cfg = pipe.model.config
NL = cfg.num_hidden_layers
NKV = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
DH = cfg.hidden_size // cfg.num_attention_heads
D = 2 * NKV * DH
tok = pipe.tokenizer

hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
LONGBENCH_REV = os.environ.get("LONGBENCH_REV", "2e9ade51ebf45d98942056c0716234f9d5d257d5")   # pinned Table-1/2 snapshot (drift guard; SETUP_CANONICAL.md)
snap = f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/{LONGBENCH_REV}"
assert os.path.isdir(snap), f"canonical LongBench snapshot {LONGBENCH_REV} not found under {hub}"
df = pd.read_parquet(glob.glob(f"{snap}/gov_report/*.parquet")[0])
ids = tok("\n\n".join(df["context"].tolist()[:60]), return_tensors="pt").input_ids[0][:L_TARGET]
context = tok.decode(ids, skip_special_tokens=True)
L = int(tok(context, return_tensors="pt").input_ids.numel())
print(f"ctx={L} layers={NL} n_kv={NKV} d_h={DH} D={D}", flush=True)


def prefill(press):
    torch.cuda.synchronize(); t = time.time()
    with torch.inference_mode():
        pipe(context, questions=[""], answer_prefix="", press=press, max_new_tokens=1, max_context_length=None)
    torch.cuda.synchronize(); return time.time() - t


for _ in range(2): prefill(None)                                    # warm the model
t_full = min(prefill(None) for _ in range(3))

press = VarRatePress(PCA_BASES, target_kr=KR)
prefill(press)                                                       # warm + load bases
press.prof = True; press.times = {}
t_vr = prefill(press)
stages = dict(press.times)
tot_ms = stages.pop("_total", 0.0)

print(f"\nprefill full   = {t_full*1000:8.1f} ms")
print(f"prefill varrate= {t_vr*1000:8.1f} ms   (+{100*(t_vr/t_full-1):.1f}%)")
print(f"compress() total (sum over {NL} layers) = {tot_ms:8.1f} ms  "
      f"= {100*tot_ms/(t_vr*1000):.1f}% of varrate prefill\n")
print(f"{'stage':20s} {'ms':>9s} {'% of compress':>14s} {'% of full prefill':>18s}")
print("-" * 66)
for k, v in sorted(stages.items(), key=lambda x: -x[1]):
    print(f"{k:20s} {v:9.1f} {100*v/max(tot_ms,1e-9):13.1f}% {100*v/(t_full*1000):17.1f}%")

# --- analytic floor: the two PCA matmuls are the only inherent cost ---
maxr = press.bases[0].shape[0]
pca_flops = 2 * (2 * L * D * maxr) * NL          # project + reconstruct, 2 FLOP per MAC
fwd_flops = 2 * 8.03e9 * L                       # ~2*N_params per token for a forward pass (8.03B params)
print(f"\nanalytic: PCA project+reconstruct = {pca_flops/1e12:.2f} TFLOP; "
      f"model forward = {fwd_flops/1e12:.2f} TFLOP  -> {100*pca_flops/fwd_flops:.2f}% of prefill FLOPs")
print("  => any overhead above that is implementation (fp32 casts, unfused ops, cdist), not a FLOP floor.")

json.dump({"ctx": L, "t_full_ms": t_full*1000, "t_varrate_ms": t_vr*1000,
           "overhead_pct": 100*(t_vr/t_full-1), "compress_total_ms": tot_ms, "stages_ms": stages,
           "pca_flops_pct_of_forward": 100*pca_flops/fwd_flops},
          open(f"{OUT}/results.json", "w"), indent=2)
print("\nPROFILE_VARRATE_DONE", flush=True)
