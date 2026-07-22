"""
VarRateFp16StorePress -- VarRate reconstructed from fp16-STORED coefficients + fp16 exact tokens.

This measures the ACCURACY of the realized store-compressed 20% footprint: the coefficients and the exact
(anchor + recent) tokens are rounded to fp16 -- exactly what a store-compressed fp16 cache holds -- BEFORE
reconstruction. Everything else is identical to the paper's VarRatePress, so any accuracy delta versus the
fp32 reconstruct-in-place codec is attributable ONLY to fp16 coefficient storage.

It subclasses the EVAL-DIR VarRatePress (baselines/kvpress/evaluation/varrate_press.py) -- the exact codec that
produced the paper's accuracy tables -- so the comparison is apples-to-apples. The runner puts that dir on
sys.path, so `from varrate_press import VarRatePress` here resolves to the paper's eval-dir version.

ISOLATION: this file lives outside the paper codebase; it imports the codec read-only and changes nothing there.
"""
import torch
from varrate_press import VarRatePress, waterfill      # eval-dir codec (put on sys.path by the runner)
from pca_press import rotate_half, _refs                # eval-dir helpers


def _fp16(x):
    """Round-trip through fp16 == exactly the fp16 store rounding (store fp16, read back fp32)."""
    return x.to(torch.float16).to(torch.float32)


class VarRateFp16StorePress(VarRatePress):
    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        # Faithful copy of eval-dir VarRatePress.compress (minus the opt-in prof/measure_fp instrumentation),
        # with two added fp16 round-trips marked below. Reconstruction math is otherwise byte-for-byte the parent's.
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
        if self.signal == "random":
            g = torch.Generator(device=keys.device).manual_seed(l * 9973 + L)
            sal = torch.rand(L, device=keys.device, generator=g)
        else:
            sal = self.snap.score(module, hidden_states, keys, values, attentions, kwargs)[0].mean(0)
        scd = sal[coded]; scn = (scd - scd.min()) / (scd.max() - scd.min() + 1e-6)
        Bdg = D * (self.target_kr * L - nref)
        if self.alloc == "fixed":
            K = max(0, min(int(round((Bdg - scn.numel() * self.rmin) / max(1, maxr - self.rmin))), scn.numel()))
            rc = torch.full_like(scn, float(self.rmin))
            if K > 0: rc[scn.topk(K).indices] = float(maxr)
        else:
            rc = waterfill(scn, Bdg, self.rmin, maxr)
        rvec = torch.zeros(L, device=keys.device); rvec[coded] = rc.float()
        Vh = self.bases[l].to(keys.device, torch.float32)
        cproj = (kv - rm) @ Vh.T                                                   # [L, maxr] fp32 coefficients
        if self.qbits < 16: cproj = self._gwq(cproj, self.qbits)
        cproj = _fp16(cproj)                                                        # <== fp16 STORE of coefficients (the 20% footprint)
        M = (torch.arange(maxr, device=keys.device)[None] < rvec[:, None]).float()
        kvh = rm + (cproj * M) @ Vh
        kvh[ism] = _fp16(kv[ism])                                                   # <== fp16 STORE of exact tokens (lossless for bf16-origin values)
        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s).to(keys.dtype)
        return kh, vh.to(values.dtype)
