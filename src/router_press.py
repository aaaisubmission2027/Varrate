"""
RouterPress — the family-router (paper contribution): per-KV-head routing by pre-RoPE key concentration.
High-concentration heads (clustered keys -> diffuse attention) -> calibrated PCA residual codec (per-head basis).
Low-concentration heads (peaky attention) -> SnapKV-style top-K selection (top-K exact, rest -> ref-mean).
Each head gets the SAME per-head budget (target_kr), so total memory == target_kr (matched-budget vs pure codec /
pure selection). Runs inside evaluate.py's pipeline -> identical prompt + scoring. Sweep via env:
ROUTER_KR (default .45), ROUTER_DIFFUSE_FRAC (default .5), ROUTER_INVERT (1 => low-conc -> codec).
"""
import os, torch
from kvpress.presses.base_press import BasePress
from kvpress.presses.snapkv_press import SnapKVPress
from pca_press import rotate_half, _refs


class RouterPress(BasePress):
    def __init__(self, bases_path, stride=16, knn=4, window_size=64):
        self.bases_path = bases_path; self.state = None
        self.stride = stride; self.knn = knn
        self.snap = SnapKVPress(window_size=window_size)
        self.target_kr = float(os.environ.get("ROUTER_KR", "0.45"))
        self.diffuse_frac = float(os.environ.get("ROUTER_DIFFUSE_FRAC", "0.5"))
        self.invert = os.environ.get("ROUTER_INVERT", "0") == "1"
        self.compression_ratio = 1.0 - self.target_kr

    def _load(self):
        if self.state is None:
            self.state = torch.load(self.bases_path, map_location="cpu")
            self.bases = self.state["bases"]

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        self._load(); l = module.layer_idx
        B, nkv, L, dh = keys.shape; Dh = 2 * dh
        if L < 128 or l not in self.bases:
            return keys, values
        cos, sin = kwargs["position_embeddings"]; c = cos[:, None].float(); s = sin[:, None].float()
        kf = keys.float()
        kp = (kf * c - rotate_half(kf) * s)[0]                    # UN-ROTATE -> pre-RoPE [nkv,L,dh]
        vp = values[0].float()
        conc = kp.mean(1).norm(dim=-1) / kp.norm(dim=-1).mean(1).clamp_min(1e-6)   # per-head key concentration [nkv]
        if self.invert: conc = -conc
        ndiff = max(0, min(nkv, round(self.diffuse_frac * nkv)))
        diff = set(torch.topk(conc, ndiff).indices.tolist()) if ndiff > 0 else set()   # high-conc -> diffuse(codec)
        scores = self.snap.score(module, hidden_states, keys, values, attentions, kwargs)[0]   # [nkv,L] SnapKV importance
        K_keep = max(1, round(self.target_kr * L))               # peaky budget: keep K tokens
        nref = (L + self.stride - 1) // self.stride
        r_d = int(round((self.target_kr * L - nref) * Dh / max(1, (L - nref))))      # diffuse rank for same budget
        r_d = max(1, min(r_d, Dh))
        kout = kp.clone(); vout = vp.clone()
        for h in range(nkv):
            x = torch.cat([kp[h], vp[h]], -1)                    # [L, Dh]
            rm, ism = _refs(x, self.stride, self.knn)
            if h in diff:                                        # DIFFUSE -> per-head PCA codec
                Vh = self.bases[l][h][:r_d].to(x.device, x.dtype)
                xh = rm + ((x - rm) @ Vh.T) @ Vh; xh[ism] = x[ism]
            else:                                               # PEAKY -> SnapKV top-K exact, rest ref-mean
                topk = scores[h].topk(min(K_keep, L)).indices
                xh = rm.clone(); xh[topk] = x[topk]
            kout[h] = xh[:, :dh]; vout[h] = xh[:, dh:]
        kh = (kout[None] * c + rotate_half(kout[None]) * s).to(keys.dtype)           # RE-ROTATE -> post-RoPE
        return kh, vout[None].to(values.dtype)
