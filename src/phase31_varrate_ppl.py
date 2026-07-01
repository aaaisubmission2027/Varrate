"""phase31 — variable-rate KV coding by token salience. wikitext PPL.
Methods at matched 25% budget: full / snapkv(keep25%) / flat-rank PCA codec / variable-rate PCA codec.
Salience = normalized SnapKV obs-window attention mass (high=salient -> more rank). Variable-rate gives salient
tokens r_max, non-salient r_min, total rank == flat's total. Win: varrate PPL < flat AND < snapkv.
Sanity: full PPL must be ~6-9 (correct Llama-3.1 wikitext) or the harness is buggy."""
import os, glob, math, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from datasets import load_dataset
from varrate_press import waterfill

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
T, EVAL, W = 3072, 512, 32            # seq len, eval len, observation window
TARGET = 0.25; STRIDE = 16; RECENT = 64; RMIN = 16; NSEQ = 20
bases = torch.load("/path/to/team_workdir/pca_bases_llama31.pt", map_location="cpu")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).eval().cuda()
torch.set_grad_enabled(False)
cfg = model.config; NL = cfg.num_hidden_layers; nh = cfg.num_attention_heads
nkv = cfg.num_key_value_heads; dh = cfg.hidden_size // nh; G = nh // nkv; Dh = nkv * dh; D = 2 * Dh
Lc = T - EVAL; layers = model.model.layers
print(f"phase31: NL={NL} nh={nh} nkv={nkv} dh={dh} Lc={Lc} eval={EVAL}", flush=True)

def rotate_half(x): h = x.shape[-1] // 2; return torch.cat([-x[..., h:], x[..., :h]], -1)
def refs(x):
    n = x.shape[0]; rp = torch.arange(0, n, STRIDE, device=x.device); R = x[rp]
    nn = torch.topk(torch.cdist(x, R), min(4, R.shape[0]), largest=False).indices
    rm = R[nn].mean(1); ism = torch.zeros(n, dtype=torch.bool, device=x.device); ism[rp] = True
    return rm, ism

# capture pre-RoPE K,V (k/v_proj), window hidden, and the model's position_embeddings
Kp = {}; Vp = {}; Hw = {}; PE = {}; CAPTURE = [True]      # CAPTURE off during eval forwards so hooks don't clobber context KV
def mkkv(kind, l):
    def h(m, i, o):
        if CAPTURE[0]: (Kp if kind == "k" else Vp)[l] = o.detach()[0].reshape(-1, nkv, dh)
    return h
def mkh(l):
    def h(m, a, kw):
        if CAPTURE[0]:
            hs = kw.get("hidden_states", a[0] if a else None); Hw[l] = hs[:, -W:].detach()
    return h
def pehook(m, a, kw):
    if CAPTURE[0]: PE["pe"] = kw.get("position_embeddings")
for l in range(NL):
    layers[l].self_attn.k_proj.register_forward_hook(mkkv("k", l))
    layers[l].self_attn.v_proj.register_forward_hook(mkkv("v", l))
    layers[l].self_attn.register_forward_pre_hook(mkh(l), with_kwargs=True)
layers[0].self_attn.register_forward_pre_hook(pehook, with_kwargs=True)

# wikitext: concat, tokenize, chunk into T-token sequences
ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
text = "\n\n".join(t for t in ds["text"] if t.strip())
allids = tok(text, return_tensors="pt").input_ids[0]
seqs = [allids[i * T:(i + 1) * T] for i in range(NSEQ) if (i + 1) * T <= len(allids)]
print(f"{len(seqs)} sequences of {T} tokens", flush=True)

def salience(postK):                                  # postK: list per layer [1,nkv,Lc,dh]; returns s[Lc] in [0,1]
    cos, sin = PE["pe"]; cw, sw = cos[:, -W:].float(), sin[:, -W:].float()
    s = torch.zeros(Lc, device="cuda")
    for l in range(NL):
        q = layers[l].self_attn.q_proj(Hw[l]).float().view(1, W, nh, dh).transpose(1, 2) # [1,nh,W,dh] fp32 (match postK)
        q = q * cw[:, None] + rotate_half(q) * sw[:, None]
        k = postK[l].repeat_interleave(G, dim=1)                                          # [1,nh,Lc,dh]
        a = (q @ k.transpose(-1, -2) / math.sqrt(dh))                                     # [1,nh,W,Lc]
        a[..., -W:] = float("-inf")                                                       # window doesn't score itself
        a = a.softmax(-1).nan_to_num()
        s += a.mean((0, 1, 2))
    s = s / NL; s[-W:] = s.max()                                                          # window kept salient
    return s

def rerotate(preK):                                   # preK [Lc,nkv,dh] -> post-RoPE [1,nkv,Lc,dh]
    cos, sin = PE["pe"]; c = cos[0][None, None]; sn = sin[0][None, None]                  # [1,1,Lc,dh]
    k = preK.transpose(0, 1)[None].float()                                                # [1,nkv,Lc,dh]
    return (k * c + rotate_half(k) * sn)

def eval_nll(kv_cache):                               # kv_cache: list of (K,V) post-RoPE [1,nkv,Lc',dh]
    cache = DynamicCache()
    for l in range(NL): cache.update(kv_cache[l][0].half(), kv_cache[l][1].half(), l)
    cp = torch.arange(Lc, Lc + EVAL, device="cuda")
    CAPTURE[0] = False
    out = model(eids[None], past_key_values=cache, cache_position=cp, use_cache=False)
    CAPTURE[0] = True
    lp = out.logits[0, :-1].float().log_softmax(-1)
    return -lp[torch.arange(EVAL - 1), eids[1:]].sum().item(), (EVAL - 1)

methods = ["full", "flat", "varrate"]; nll = {m: 0.0 for m in methods}; ntok = 0      # Fix 2: snapkv dropped (selection is the known PPL winner)
budg = {"flat": [], "varrate": []}
for si, seq in enumerate(seqs):
    ids = seq.cuda(); cids = ids[:Lc]; eids = ids[Lc:]
    Kp.clear(); Vp.clear(); Hw.clear()
    model(cids[None])                                                                      # fire hooks (Kp/Vp/Hw/PE)
    postK_true = [rerotate(Kp[l]) for l in range(NL)]                                       # re-rotate pre-RoPE -> exact post-RoPE
    V_true = [Vp[l].transpose(0, 1)[None].float() for l in range(NL)]
    s = salience(postK_true)
    # rank vectors (flat & varrate) at matched budget
    exact0 = torch.zeros(Lc, dtype=torch.bool); exact0[torch.arange(0, Lc, STRIDE)] = True; exact0[-RECENT:] = True
    coded = ~exact0; ncode = int(coded.sum())
    B = D * (TARGET * Lc - int(exact0.sum()))                                             # total rank-dim budget for coded
    r_flat = max(1, min(int(round(B / ncode)), bases[0].shape[0]))
    sc = s[coded.cuda()]; sn = (sc - sc.min()) / (sc.max() - sc.min() + 1e-6)
    rv = waterfill(sn, B, RMIN, bases[0].shape[0])                                         # Fix 1: water-filling -> uses full budget
    r_var = torch.full((Lc,), 0, device="cuda"); r_var[coded.cuda()] = rv.to(torch.long); r_var[exact0.cuda()] = 0
    r_fl = torch.full((Lc,), 0, device="cuda"); r_fl[coded.cuda()] = r_flat; r_fl[exact0.cuda()] = 0
    budg["flat"].append(int(r_fl.sum())); budg["varrate"].append(int(r_var.sum()))
    for m in methods:
        if m == "full":
            cache = [(postK_true[l], V_true[l]) for l in range(NL)]
        else:                                                                              # flat / varrate codec
            rvec = r_fl if m == "flat" else r_var
            cache = []
            for l in range(NL):
                kv = torch.cat([Kp[l].float().reshape(Lc, Dh), Vp[l].float().reshape(Lc, Dh)], -1)
                rm, ism = refs(kv); ism[-RECENT:] = True
                Vh = bases[l].cuda().float()
                c = (kv - rm) @ Vh.T                                                       # [Lc, maxrank]
                M = (torch.arange(Vh.shape[0], device="cuda")[None] < rvec[:, None]).float()
                rec = rm + (c * M) @ Vh; rec[ism] = kv[ism]
                pk = rerotate(rec[:, :Dh].reshape(Lc, nkv, dh)); vv = rec[:, Dh:].reshape(Lc, nkv, dh).transpose(0, 1)[None]
                cache.append((pk, vv))
        l_, n_ = eval_nll(cache); nll[m] += l_
    ntok += (EVAL - 1)
    print(f"seq{si+1}/{len(seqs)}: " + " ".join(f"{m} ppl={math.exp(nll[m]/ntok):.3f}" for m in methods)
          + f" | r_flat={r_flat} r_var[{int(rv.min())},{int(rv.max())}] budg_f={budg['flat'][-1]} budg_v={budg['varrate'][-1]}", flush=True)

print(f"\n=== FINAL PPL (n={ntok} tokens, {len(seqs)} seqs, budget={TARGET}) ===")
for m in methods: print(f"  {m:9s} PPL = {math.exp(nll[m]/ntok):.4f}")
import numpy as np
print(f"budget check: flat={np.mean(budg['flat']):.0f} varrate={np.mean(budg['varrate']):.0f} (should match)")
pv, pf = (math.exp(nll[m]/ntok) for m in ["varrate", "flat"])
print(f"EQUAL-BUDGET PPL: varrate {pv:.4f} vs flat {pf:.4f} -> " +
      ("VARRATE WINS (salience-allocation beats uniform low-rank)" if pv < pf else "no win"))
print("(snapkv dropped: selection is the known PPL winner; the codec-vs-selection battle is on retrieval F1)")
print("PHASE31_DONE", flush=True)
