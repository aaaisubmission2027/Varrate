"""Calibrate per-layer PCA bases for PCAPress on Llama-3.1-8B-Instruct from PRE-RoPE residuals (k_proj/v_proj
hooks), matching the press which un-rotates post-RoPE keys back to pre-RoPE before coding. Saves bases to disk."""
import os, glob, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from pca_press import _refs

MODEL = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
STRIDE = 16; KNN = 4; MAXRANK = int(os.environ.get("CALIB_MAXRANK", "1024")); MAXLEN = 6000   # R-cap ablation needs CALIB_MAXRANK=2048 for the no-cap arm (audit R1: was hardcoded 1024, silently degrading R=2048->R=1024)
OUT = os.environ.get("CALIB_OUT", "/path/to/team_workdir/pca_bases_llama31.pt")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).eval().cuda()
torch.set_grad_enabled(False)
cfg = model.config; NL = cfg.num_hidden_layers; nkv = cfg.num_key_value_heads; dh = cfg.hidden_size // cfg.num_attention_heads
print(f"calibrating PRE-RoPE PCA bases: {NL} layers, maxrank={MAXRANK}", flush=True)

Kp = {}; Vp = {}; hooks = []
def mk(kind, l):
    def h(m, i, o): (Kp if kind == "k" else Vp)[l] = o.detach()[0].reshape(-1, nkv, dh)
    return h
layers = model.model.layers
for l in range(NL):
    sa = layers[l].self_attn
    hooks += [sa.k_proj.register_forward_hook(mk("k", l)), sa.v_proj.register_forward_hook(mk("v", l))]

hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
LONGBENCH_REV = os.environ.get("LONGBENCH_REV", "2e9ade51ebf45d98942056c0716234f9d5d257d5")   # pinned Table-1/2 snapshot (drift guard; SETUP_CANONICAL.md -- calibrating on a drifted snapshot was the root of the bfxa basis mess)
snap = f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/{LONGBENCH_REV}"
assert os.path.isdir(snap), f"canonical LongBench snapshot {LONGBENCH_REV} not found under {hub}"
ctxs = []
_TASKS = os.environ.get("CALIB_TASKS", "narrativeqa gov_report hotpotqa").split()
_SL = int(os.environ.get("CALIB_SLICE", "0"))
print(f"calib tasks={_TASKS} slice=[{_SL}:{_SL+2}] -> {OUT}", flush=True)
for t in _TASKS:
    df = load_dataset("parquet", data_files=glob.glob(f"{snap}/{t}/*.parquet"), split="train").to_pandas()
    ctxs += list(df["context"].iloc[_SL:_SL + 2])
print(f"{len(ctxs)} calibration contexts", flush=True)

acc = {l: [] for l in range(NL)}
for i, c in enumerate(ctxs):
    ids = tok(c, return_tensors="pt", truncation=True, max_length=MAXLEN).input_ids.cuda()
    Kp.clear(); Vp.clear(); model(ids)
    for l in range(NL):
        L = Kp[l].shape[0]; Dh = nkv * dh
        kv = torch.cat([Kp[l].reshape(L, Dh).float(), Vp[l].reshape(L, Dh).float()], -1)
        rm, ism = _refs(kv, STRIDE, KNN); acc[l].append((kv - rm)[~ism].cpu())
    torch.cuda.empty_cache(); print(f"  ctx {i+1}/{len(ctxs)} len {ids.shape[1]}", flush=True)
for h in hooks: h.remove()

bases = {}
for l in range(NL):
    rc = torch.cat(acc[l], 0).cuda()
    bases[l] = torch.linalg.svd(rc, full_matrices=False)[2][:MAXRANK].cpu().contiguous(); del rc
torch.save(bases, OUT)
print(f"SAVED {OUT} | layers={len(bases)} | basis shape={tuple(bases[0].shape)}", flush=True)
print("CALIB_DONE", flush=True)
