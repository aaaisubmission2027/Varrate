"""
PCAPress — our training-free calibrated-PCA residual codec as a KVPress press, for apples-to-apples LongBench
comparison (same evaluate.py prompt + generation + scoring; only the compression differs).
KVPress hands the press POST-RoPE keys, but our codec is designed for PRE-RoPE keys (RoPE's per-position rotation
makes post-RoPE keys high-rank). So per layer: UN-ROTATE keys -> pre-RoPE, form all-head concat [L,2nkvdh] with V,
strided refs + ref-mean, reconstruct residual with calibrated rank-r SVD basis (r per-context for conceptual KR),
then RE-ROTATE keys. Returns same-length KV (low-rank values). Bases calibrated offline (calibrate_pca.py) on
PRE-RoPE residuals. KVPress's token-KR shows ~100%; true value-compression KR labelled manually.
"""
import torch
from kvpress.presses.base_press import BasePress


def get_kv(cache, l):
    if hasattr(cache, "layers"):
        return cache.layers[l].keys, cache.layers[l].values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[l], cache.value_cache[l]
    return cache[l][0], cache[l][1]


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def _refs(kv, stride, knn):
    n = kv.shape[0]; rp = torch.arange(0, n, stride, device=kv.device); R = kv[rp]
    nn = torch.topk(torch.cdist(kv, R), min(knn, R.shape[0]), largest=False).indices
    rm = R[nn].mean(1); ism = torch.zeros(n, dtype=torch.bool, device=kv.device); ism[rp] = True
    return rm, ism


class PCAPress(BasePress):
    def __init__(self, bases_path, target_kr=0.45, stride=16, knn=4, recent=64):
        self.bases_path = bases_path; self.bases = None
        self.target_kr = target_kr; self.stride = stride; self.knn = knn; self.recent = recent
        self.compression_ratio = 1.0 - target_kr                  # only for evaluate.py run-naming

    def _load(self):
        if self.bases is None:
            self.bases = torch.load(self.bases_path, map_location="cpu")

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        self._load(); l = module.layer_idx
        B, nkv, L, dh = keys.shape; Dh = nkv * dh; D = 2 * Dh
        if L < 64 or l not in self.bases:
            return keys, values
        cos, sin = kwargs["position_embeddings"]                  # [B, L, dh]
        c = cos[:, None, :, :].float(); s = sin[:, None, :, :].float()   # fp32, broadcast over kv-heads
        kf = keys.float()
        kpre = kf * c - rotate_half(kf) * s                       # UN-ROTATE -> pre-RoPE keys [B,nkv,L,dh] (fp32)
        k = kpre[0].permute(1, 0, 2).reshape(L, Dh); v = values[0].float().permute(1, 0, 2).reshape(L, Dh)
        kv = torch.cat([k, v], -1)
        rm, ism = _refs(kv, self.stride, self.knn)
        if self.recent > 0: ism[max(0, L - self.recent):] = True  # keep the recent window (the query) EXACT, like selection methods
        nref = int(ism.sum())
        r = int(round((self.target_kr * L * D - nref * D) / max(1, (L - nref))))
        r = max(16, min(r, L - 1, self.bases[l].shape[0]))
        Vh = self.bases[l][:r].to(keys.device, torch.float32)
        kvh = rm + ((kv - rm) @ Vh.T) @ Vh; kvh[ism] = kv[ism]
        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]   # pre-RoPE [1,nkv,L,dh] (fp32)
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s).to(keys.dtype)     # RE-ROTATE -> post-RoPE
        return kh, vh.to(values.dtype)
