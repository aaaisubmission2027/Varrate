"""Oracle-rank ablation (passage_retrieval), all in one harness for a shared baseline:
  full   = uncompressed (sanity, must be 100)
  flat   = uniform-rank codec (KR=20)
  mass   = variable-rate by SnapKV attention-mass (our method)
  oracle = variable-rate by the GOLD answer-span (the ceiling)
Per example: chat-template the context (KVPress separator trick), locate 'Paragraph N', prefill, reconstruct each way
at matched KR=20, greedy-generate, score. mass vs oracle now shares the exact same flat baseline -> airtight."""
import os, glob, re, math, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import pandas as pd
from pca_press import rotate_half, _refs
from varrate_press import waterfill
from benchmarks.longbench.calculate_metrics import dataset2metric

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
KR = 0.20; STRIDE = 16; KNN = 4; RECENT = 64; RMIN = 16; W = 64; NEX = 100; MAXNEW = 52; MAXLEN = 30000
bases = torch.load("/path/to/team_workdir/pca_bases_llama31.pt", map_location="cpu")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).eval().cuda()
torch.set_grad_enabled(False)
cfg = model.config; NL = cfg.num_hidden_layers; nh = cfg.num_attention_heads
nkv = cfg.num_key_value_heads; dh = cfg.hidden_size // nh; G = nh // nkv; Dh = nkv * dh; D = 2 * Dh
EOS = cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
metric = dataset2metric["passage_retrieval_en"]
print(f"oracle ablation: {NL}L nh={nh} nkv={nkv} dh={dh} KR={KR}", flush=True)

Kp = {}; Vp = {}; Hw = {}; PE = {}; CAP = [True]
def mkkv(kind, l):
    def h(m, i, o):
        if CAP[0]: (Kp if kind == "k" else Vp)[l] = o.detach()[0].reshape(-1, nkv, dh)
    return h
def mkh(l):
    def h(m, a, kw):
        if CAP[0]:
            hs = kw.get("hidden_states", a[0] if a else None); Hw[l] = hs[:, -W:].detach()
    return h
def peh(m, a, kw):
    if CAP[0]: PE["pe"] = kw.get("position_embeddings")
for l in range(NL):
    sa = model.model.layers[l].self_attn
    sa.k_proj.register_forward_hook(mkkv("k", l)); sa.v_proj.register_forward_hook(mkkv("v", l))
    sa.register_forward_pre_hook(mkh(l), with_kwargs=True)
model.model.layers[0].self_attn.register_forward_pre_hook(peh, with_kwargs=True)

def rerotate(preK, cos, sin):
    c = cos[0][None, None]; s = sin[0][None, None]; k = preK.transpose(0, 1)[None].float()
    return k * c + rotate_half(k) * s

def mass_salience(L):                                                              # SnapKV obs-window attention mass, per token
    cos, sin = PE["pe"]; cw = cos[0, -W:][None, None].float(); sw = sin[0, -W:][None, None].float()
    s = torch.zeros(L, device="cuda")
    for l in range(NL):
        q = model.model.layers[l].self_attn.q_proj(Hw[l]).float().view(1, W, nh, dh).transpose(1, 2)
        q = q * cw + rotate_half(q) * sw
        k = rerotate(Kp[l], cos, sin).repeat_interleave(G, dim=1)
        a = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        a[..., -W:] = float("-inf"); a = a.softmax(-1).nan_to_num()
        s += a.mean((0, 1, 2))
    return torch.nn.functional.avg_pool1d((s / NL)[None, None], 5, stride=1, padding=2)[0, 0]

def build_cache(L, sal, method):
    cos, sin = PE["pe"]; cache = DynamicCache()
    for l in range(NL):
        if method == "full":
            cache.update(rerotate(Kp[l], cos, sin).half(), Vp[l].transpose(0, 1)[None].half(), l); continue
        kv = torch.cat([Kp[l].float().reshape(L, Dh), Vp[l].float().reshape(L, Dh)], -1)
        rm, ism = _refs(kv, STRIDE, KNN); ism[-RECENT:] = True
        coded = ~ism; nref = int(ism.sum()); maxr = bases[l].shape[0]
        scd = sal[coded]; scn = (scd - scd.min()) / (scd.max() - scd.min() + 1e-6)
        rc = waterfill(scn, D * (KR * L - nref), RMIN, maxr)
        rv = torch.zeros(L, device=kv.device); rv[coded] = rc
        Vh = bases[l].cuda().float(); M = (torch.arange(maxr, device=kv.device)[None] < rv[:, None]).float()
        rec = rm + ((kv - rm) @ Vh.T * M) @ Vh; rec[ism] = kv[ism]
        pk = rerotate(rec[:, :Dh].reshape(L, nkv, dh), cos, sin).half()
        vv = rec[:, Dh:].reshape(L, nkv, dh).transpose(0, 1)[None].half()
        cache.update(pk, vv, l)
    return cache

def generate(cache, qids):
    CAP[0] = False
    out = model(qids, past_key_values=cache, use_cache=True); g = [out.logits[0, -1].argmax()]
    for _ in range(MAXNEW - 1):
        out = model(g[-1].view(1, 1), past_key_values=cache, use_cache=True); nid = out.logits[0, -1].argmax()
        if nid.item() in EOS: break
        g.append(nid)
    CAP[0] = True
    return tok.decode(torch.stack(g), skip_special_tokens=True)

snap = '/path/to/team_workdir/hf_cache/hub/datasets--Xnhyacinth--LongBench/snapshots/2e9ade51ebf45d98942056c0716234f9d5d257d5'   # pinned Table-1/2 snapshot (was newest-in-cache glob)
df = pd.read_parquet(glob.glob(f'{snap}/passage_retrieval_en/*.parquet')[0]).sample(frac=0.5, random_state=42).reset_index(drop=True)
R = {"full": [], "flat": [], "mass": [], "oracle": []}; done = 0
for idx in range(len(df)):
    if done >= NEX: break
    r = df.iloc[idx]; ctx_text = r["context"] + r["question"]; gold = r["answers"][0]
    N = int(re.search(r'Paragraph (\d+)', gold).group(1))
    sep = "#" * (len(ctx_text) + 10)
    templ = tok.apply_chat_template([{"role": "user", "content": ctx_text + sep}], add_generation_prompt=True, tokenize=False)
    cstr, qsuf = templ.split(sep)
    m = re.search(rf'Paragraph {N}:', cstr)
    if not m: continue
    a0 = m.start(); m2 = re.search(rf'Paragraph {N+1}:', cstr); a1 = m2.start() if m2 else cstr.find("abstract", a0)
    enc = tok(cstr, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=MAXLEN, return_tensors="pt")
    cids = enc["input_ids"].cuda(); offs = enc["offset_mapping"][0].tolist(); L = cids.shape[1]
    amask = torch.zeros(L, device="cuda")
    for t, (a, b) in enumerate(offs):
        if b > a and a >= a0 and b <= a1: amask[t] = 1.0
    if amask.sum() < 3: continue
    qids = tok(qsuf + r["answer_prefix"], add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    Kp.clear(); Vp.clear(); Hw.clear(); CAP[0] = True; model(cids); CAP[0] = False
    sals = {"full": None, "flat": torch.ones(L, device="cuda"), "mass": mass_salience(L), "oracle": amask}
    for meth in ["full", "flat", "mass", "oracle"]:
        ans = generate(build_cache(L, sals[meth], meth), qids)
        R[meth].append(100.0 * metric(ans.lstrip(), gold, all_classes=None))
    done += 1
    if done % 20 == 0: print(f"  {done}/{NEX}: " + " ".join(f"{m}={sum(R[m])/len(R[m]):.1f}" for m in R), flush=True)

import numpy as np
for m in ["full", "flat", "mass", "oracle"]:
    a = np.array(R[m]); print(f"  {m:7s} = {a.mean():.1f} ±{1.96*a.std()/max(1,len(a))**0.5:.1f} (n={len(a)})")
import json
os.makedirs("/path/to/team_workdir/KV_compression/results/oracle", exist_ok=True)
json.dump({m: {"passage_retrieval_en": {"mean": round(float(np.array(R[m]).mean()), 2),
    "n": len(R[m]), "ci95": round(float(1.96*np.array(R[m]).std()/max(1,len(R[m]))**0.5), 3)}} for m in R},
    open("/path/to/team_workdir/KV_compression/results/oracle/oracle_passage.json", "w"), indent=2)
print("SAVED oracle_passage.json", flush=True)
print("ORACLE_DONE", flush=True)
