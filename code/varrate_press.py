"""VarRatePress — variable-rate KV coding by token salience (phase31 as a KVPress press, for F1).
Same all-head joint PCA basis + refs + recent as PCAPress, but per-token rank r_t is allocated by SnapKV
obs-window attention salience via WATER-FILLING (clamp at maxrank, redistribute excess) so total rank == flat's
budget exactly. Salient tokens -> high rank (sharp), diffuse -> r_min. Equal-budget vs flat codec and snapkv.
"""
import torch
from kvpress.presses.base_press import BasePress
from kvpress.presses.snapkv_press import SnapKVPress
from pca_press import rotate_half, _refs


def waterfill(s, B, rmin, rmax, iters=60):
    """Allocate budget B over tokens, r_i in [rmin,rmax], proportional to salience s_i, sum(r)=B (water-filling)."""
    n = s.numel(); dev = s.device
    if B <= n * rmin: return torch.full((n,), float(rmin), device=dev)
    if B >= n * rmax: return torch.full((n,), float(rmax), device=dev)
    r = torch.full((n,), float(rmin), device=dev); active = torch.ones(n, dtype=torch.bool, device=dev)
    for _ in range(iters):
        rem = B - r.sum()
        if rem <= 1e-3 or not active.any(): break
        sa = torch.where(active, s, torch.zeros_like(s)); tot = sa.sum()
        if tot <= 1e-9:
            r = torch.where(active, r + rem / active.sum(), r); break
        nr = torch.where(active, r + rem * sa / tot, r)
        over = active & (nr > rmax)
        if over.any():
            r = torch.where(over, torch.full_like(r, float(rmax)), r); active = active & ~over   # clamp, redistribute next iter
        else:
            r = nr; break
    return r.clamp(rmin, rmax)


class VarRatePress(BasePress):
    def __init__(self, bases_path, target_kr=0.20, stride=16, knn=4, recent=64, rmin=16, window=64,
                 signal="mass", alloc="waterfill", qbits=16):                     # qbits<16 -> compose w/ coefficient quantization
        self.bases_path = bases_path; self.bases = None
        self.target_kr = target_kr; self.stride = stride; self.knn = knn; self.recent = recent; self.rmin = rmin
        self.signal = signal; self.alloc = alloc; self.qbits = qbits
        self.snap = SnapKVPress(window_size=window); self.compression_ratio = 1.0 - target_kr
        self.measure_fp = False; self.fp = {}                                      # opt-in footprint instrumentation

    def _load(self):
        if self.bases is None: self.bases = torch.load(self.bases_path, map_location="cpu")

    @staticmethod
    def _gwq(x, bits, group=32):                                              # group-wise quant->dequant of low-rank coeffs
        L, D = x.shape
        if D % group != 0: return x
        xg = x.reshape(L, D // group, group); qmax = 2 ** bits - 1
        mn = xg.amin(-1, keepdim=True); mx = xg.amax(-1, keepdim=True)
        scale = (mx - mn).clamp_min(1e-6) / qmax
        q = ((xg - mn) / scale).round().clamp_(0, qmax)
        return (q * scale + mn).reshape(L, D)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        self._load(); l = module.layer_idx
        B_, nkv, L, dh = keys.shape; Dh = nkv * dh; D = 2 * Dh
        if L < 128 or l not in self.bases: return keys, values
        cos, sin = kwargs["position_embeddings"]; c = cos[:, None].float(); s = sin[:, None].float()
        kf = keys.float()
        kpre = (kf * c - rotate_half(kf) * s)[0]                                   # UN-ROTATE -> pre-RoPE [nkv,L,dh]
        vp = values[0].float()
        kv = torch.cat([kpre.permute(1, 0, 2).reshape(L, Dh), vp.permute(1, 0, 2).reshape(L, Dh)], -1)
        rm, ism = _refs(kv, self.stride, self.knn)
        if self.recent > 0: ism[max(0, L - self.recent):] = True
        nref = int(ism.sum()); coded = ~ism; maxr = self.bases[l].shape[0]
        # salience -> per-coded-token rank by water-filling at the flat budget
        if self.signal == "random":                                               # ablation: random rank allocation (control)
            g = torch.Generator(device=keys.device).manual_seed(l * 9973 + L)
            sal = torch.rand(L, device=keys.device, generator=g)
        else:                                                                      # "mass" (ours): SnapKV obs-window attention
            sal = self.snap.score(module, hidden_states, keys, values, attentions, kwargs)[0].mean(0)
        scd = sal[coded]; scn = (scd - scd.min()) / (scd.max() - scd.min() + 1e-6)
        Bdg = D * (self.target_kr * L - nref)                                      # coded rank-dim budget (== flat total)
        if self.alloc == "fixed":                                                  # ablation: binary top-K@maxr, rest@rmin
            K = max(0, min(int(round((Bdg - scn.numel() * self.rmin) / max(1, maxr - self.rmin))), scn.numel()))
            rc = torch.full_like(scn, float(self.rmin))
            if K > 0: rc[scn.topk(K).indices] = float(maxr)
        else:                                                                      # graded water-filling (ours)
            rc = waterfill(scn, Bdg, self.rmin, maxr)
        if self.measure_fp:                                                        # record REAL stored-byte components (no behavior change)
            self.fp[l] = dict(L=int(L), D=int(D), nref=int(nref), coded=int(scn.numel()), knn=int(self.knn),
                              sum_r=float(rc.sum().item()), budget=float(Bdg), maxr=int(maxr), qbits=int(self.qbits),
                              r_min=float(rc.min().item()), r_max=float(rc.max().item()))
        rvec = torch.zeros(L, device=keys.device); rvec[coded] = rc.float()   # fixed-split rc inherits bf16; cast to match rvec
        Vh = self.bases[l].to(keys.device, torch.float32)
        cproj = (kv - rm) @ Vh.T                                                   # [L, maxr]
        if self.qbits < 16: cproj = self._gwq(cproj, self.qbits)                   # compose: quantize the low-rank coefficients
        M = (torch.arange(maxr, device=keys.device)[None] < rvec[:, None]).float()
        kvh = rm + (cproj * M) @ Vh; kvh[ism] = kv[ism]
        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s).to(keys.dtype)
        return kh, vh.to(values.dtype)
