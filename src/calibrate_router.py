"""Calibrate PER-HEAD pre-RoPE residual SVD bases + per-head key concentration for the family-router.
Each KV-head h gets its own basis on the [K_h,V_h] (2*dh) residual, so diffuse heads can be coded per-head
(clean memory accounting against per-head selection on peaky heads). Concentration c_h = ||mean_t k_h|| / mean_t||k_h||
(pre-RoPE keys) is saved for analysis; the press routes per-context."""
import os, glob, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
STRIDE = 16; KNN = 4; MAXLEN = 6000
OUT = "/path/to/team_workdir/router_bases_llama31.pt"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).eval().cuda()
torch.set_grad_enabled(False)
cfg = model.config; NL = cfg.num_hidden_layers; nkv = cfg.num_key_value_heads; dh = cfg.hidden_size // cfg.num_attention_heads
print(f"per-head calib: {NL} layers x {nkv} kv-heads, 2*dh={2*dh}", flush=True)

Kp = {}; Vp = {}; hooks = []
def mk(kind, l):
    def h(m, i, o): (Kp if kind == "k" else Vp)[l] = o.detach()[0].reshape(-1, nkv, dh)   # [L,nkv,dh] pre-RoPE
    return h
for l in range(NL):
    sa = model.model.layers[l].self_attn
    hooks += [sa.k_proj.register_forward_hook(mk("k", l)), sa.v_proj.register_forward_hook(mk("v", l))]

hub = os.path.join(os.environ.get("HF_HOME", "/path/to/team_workdir/hf_cache"), "hub")
LONGBENCH_REV = os.environ.get("LONGBENCH_REV", "2e9ade51ebf45d98942056c0716234f9d5d257d5")   # pinned Table-1/2 snapshot (drift guard; SETUP_CANONICAL.md)
snap = f"{hub}/datasets--Xnhyacinth--LongBench/snapshots/{LONGBENCH_REV}"
assert os.path.isdir(snap), f"canonical LongBench snapshot {LONGBENCH_REV} not found under {hub}"
ctxs = []
for t in ["narrativeqa", "gov_report", "hotpotqa", "trec", "multi_news"]:        # diverse: QA + summ + few-shot
    df = load_dataset("parquet", data_files=glob.glob(f"{snap}/{t}/*.parquet"), split="train").to_pandas()
    ctxs += list(df["context"].iloc[:2])
print(f"{len(ctxs)} calibration contexts", flush=True)

def refs(x):                                                                      # per-head strided refs + ref-mean
    n = x.shape[0]; rp = torch.arange(0, n, STRIDE, device=x.device); R = x[rp]
    nn = torch.topk(torch.cdist(x, R), min(KNN, R.shape[0]), largest=False).indices
    rm = R[nn].mean(1); ism = torch.zeros(n, dtype=torch.bool, device=x.device); ism[rp] = True
    return rm, ism

acc = {(l, h): [] for l in range(NL) for h in range(nkv)}
csum = torch.zeros(NL, nkv); nsum = torch.zeros(NL, nkv); cn = 0
for i, c in enumerate(ctxs):
    ids = tok(c, return_tensors="pt", truncation=True, max_length=MAXLEN).input_ids.cuda()
    Kp.clear(); Vp.clear(); model(ids)
    for l in range(NL):
        K = Kp[l].float(); V = Vp[l].float()                                      # [L,nkv,dh]
        csum[l] += K.mean(0).norm(dim=-1).cpu(); nsum[l] += K.norm(dim=-1).mean(0).cpu()  # concentration accum
        for h in range(nkv):
            x = torch.cat([K[:, h], V[:, h]], -1)                                  # [L, 2dh]
            rm, ism = refs(x); acc[(l, h)].append((x - rm)[~ism].cpu())
    cn += 1; torch.cuda.empty_cache(); print(f"  ctx {i+1}/{len(ctxs)} len {ids.shape[1]}", flush=True)
for hk in hooks: hk.remove()

bases = {}
for l in range(NL):
    B = torch.zeros(nkv, 2 * dh, 2 * dh)
    for h in range(nkv):
        rc = torch.cat(acc[(l, h)], 0).cuda()
        Vh = torch.linalg.svd(rc, full_matrices=False)[2]; B[h, :Vh.shape[0]] = Vh.cpu(); del rc
    bases[l] = B.contiguous()
conc = (csum / nsum).clamp(0, 1)                                                   # [NL, nkv] avg concentration
torch.save({"bases": bases, "conc": conc, "stride": STRIDE, "knn": KNN}, OUT)
print(f"SAVED {OUT} | per-head basis {tuple(bases[0].shape)} | conc range [{conc.min():.3f},{conc.max():.3f}]", flush=True)
print("ROUTER_CALIB_DONE", flush=True)
