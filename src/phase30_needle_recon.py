"""phase30 — root-cause: is the needle's KEY a PCA outlier?
For passage_retrieval_en, reconstruct pre-RoPE keys with the EXACT pca codec (same basis/refs/recent as PCAPress),
then compare per-token KEY reconstruction error on the GOLD answer-paragraph tokens vs all other codec-coded tokens.
If answer tokens have systematically higher error -> needle is an outlier -> anchoring (SARC) fixes it."""
import os, glob, re, torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
KR = 0.20; STRIDE = 16; KNN = 4; RECENT = 64; NEX = 30; MAXLEN = 14000
bases = torch.load("/path/to/team_workdir/pca_bases_llama31.pt", map_location="cpu")          # {l: [maxrank, 2048]}
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).eval().cuda()
torch.set_grad_enabled(False)
cfg = model.config; NL = cfg.num_hidden_layers; nkv = cfg.num_key_value_heads; dh = cfg.hidden_size // cfg.num_attention_heads
Dh = nkv * dh; D = 2 * Dh
print(f"phase30: {NL} layers, nkv={nkv}, dh={dh}, KR={KR}", flush=True)

Kp = {}; Vp = {}
def mk(kind, l):
    def h(m, i, o): (Kp if kind == "k" else Vp)[l] = o.detach()[0].reshape(-1, nkv, dh)
    return h
for l in range(NL):
    sa = model.model.layers[l].self_attn
    sa.k_proj.register_forward_hook(mk("k", l)); sa.v_proj.register_forward_hook(mk("v", l))

def refs(x):
    n = x.shape[0]; rp = torch.arange(0, n, STRIDE, device=x.device); R = x[rp]
    nn = torch.topk(torch.cdist(x, R), min(KNN, R.shape[0]), largest=False).indices
    rm = R[nn].mean(1); ism = torch.zeros(n, dtype=torch.bool, device=x.device); ism[rp] = True
    return rm, ism

snap = '/path/to/team_workdir/hf_cache/hub/datasets--Xnhyacinth--LongBench/snapshots/2e9ade51ebf45d98942056c0716234f9d5d257d5'   # pinned Table-1/2 snapshot (was newest-in-cache glob)
df = pd.read_parquet(glob.glob(f'{snap}/passage_retrieval_en/*.parquet')[0]).sample(frac=0.25, random_state=42).reset_index(drop=True)

ansK, nonK, ansV, nonV, pct = [], [], [], [], []
done = 0
for idx in range(len(df)):
    if done >= NEX: break
    r = df.iloc[idx]; ctx = r['context']
    N = int(re.search(r'Paragraph (\d+)', r['answers'][0]).group(1))
    m = re.search(rf'Paragraph {N}:', ctx)
    if not m: continue
    cstart = m.start(); m2 = re.search(rf'Paragraph {N+1}:', ctx)
    cend = m2.start() if m2 else (ctx.find('The following is an abstract', cstart) if ctx.find('The following is an abstract', cstart) > 0 else len(ctx))
    enc = tok(ctx + r['question'], return_offsets_mapping=True, truncation=True, max_length=MAXLEN, return_tensors='pt')
    ids = enc['input_ids'].cuda(); offs = enc['offset_mapping'][0].tolist(); L = ids.shape[1]
    ans = torch.zeros(L, dtype=torch.bool)
    for t, (a, b) in enumerate(offs):
        if b > a and a >= cstart and b <= cend: ans[t] = True
    if ans.sum() < 3: continue
    Kp.clear(); Vp.clear(); model(ids)
    kerr = torch.zeros(L); verr = torch.zeros(L); ism_pos = None
    for l in range(NL):
        kv = torch.cat([Kp[l].float().reshape(L, Dh), Vp[l].float().reshape(L, Dh)], -1)
        rm, ism = refs(kv)
        if RECENT > 0: ism[max(0, L - RECENT):] = True
        if ism_pos is None: ism_pos = ism.cpu().clone()
        nref = int(ism.sum()); rdim = int(round(D * (KR * L - nref) / max(1, (L - nref)))); rdim = max(1, min(rdim, bases[l].shape[0]))
        Vh = bases[l][:rdim].cuda().float()
        kvh = rm + ((kv - rm) @ Vh.T) @ Vh; kvh[ism] = kv[ism]
        kerr += ((kv[:, :Dh] - kvh[:, :Dh]).norm(dim=-1) / kv[:, :Dh].norm(dim=-1).clamp_min(1e-6)).cpu()
        verr += ((kv[:, Dh:] - kvh[:, Dh:]).norm(dim=-1) / kv[:, Dh:].norm(dim=-1).clamp_min(1e-6)).cpu()
    kerr /= NL; verr /= NL
    coded = ~ism_pos                                                    # exclude exact (strided refs + recent)
    aK = (ans & coded); nK = (~ans & coded)
    if aK.sum() == 0 or nK.sum() == 0: continue
    e = kerr[coded]; thr = kerr[aK].mean()
    ansK.append(float(kerr[aK].mean())); nonK.append(float(kerr[nK].mean()))
    ansV.append(float(verr[aK].mean())); nonV.append(float(verr[nK].mean()))
    pct.append(float((e < thr).float().mean()))                        # percentile-rank of answer-token mean error
    done += 1
    print(f"ex{done}: ansTok={int(aK.sum())} | Kerr ans={ansK[-1]:.4f} non={nonK[-1]:.4f} ratio={ansK[-1]/max(1e-6,nonK[-1]):.2f} | pct={pct[-1]:.2f}", flush=True)

A, B, AV, BV, P = map(np.array, (ansK, nonK, ansV, nonV, pct))
print(f"\n=== AGGREGATE (n={len(A)} passage_retrieval examples, KR={KR}) ===")
print(f"KEY error:   answer-span {A.mean():.4f}  vs  non-answer {B.mean():.4f}   ratio={A.mean()/B.mean():.3f}")
print(f"VALUE error: answer-span {AV.mean():.4f}  vs  non-answer {BV.mean():.4f}   ratio={AV.mean()/BV.mean():.3f}")
print(f"examples with answer KEY error > non-answer:  {(A>B).sum()}/{len(A)}")
print(f"mean percentile-rank of answer tokens in coded-error dist: {P.mean():.3f}  (0.5=average, >0.65=outlier)")
print("VERDICT:", "NEEDLE IS A PCA OUTLIER -> anchoring fixes it" if (A.mean()/B.mean() > 1.15 and (A>B).mean() > 0.65) else "needle NOT a clear outlier -> anchoring won't help")
print("PHASE30_DONE", flush=True)
