"""VarRateFastPress — an OPTIMIZED implementation of the SAME algorithm as VarRatePress.

`varrate_press.py` (which produced every committed accuracy number) is NOT touched. Nothing in the main tables moves.

Two separately-testable variants, so any accuracy change is attributable to exactly one cause:

  compute_dtype=torch.float32   "fast-fp32"  -- (a) + (b) only. Must reproduce the reference EXACTLY.
  compute_dtype=torch.bfloat16  "fast-bf16"  -- adds (c). Any delta is *purely* precision.

  (a) bases cached on GPU once   -- BIT-IDENTICAL. The reference does `self.bases[l].to(device, float32)` on every
                                    layer of every prefill: an 8.4 MB host->device copy x32 layers ~= 268 MB/prefill.
  (b) n_ref computed analytically-- BIT-IDENTICAL (verified exact on all L/stride/recent). The reference does
                                    `int(ism.sum())`, which forces a HOST SYNC per layer.
  (c) projection/reconstruction/RoPE in bf16 -- same algorithm, precision shifts. The KV cache is already bf16;
                                    the reference casts *up* to fp32.

DELIBERATELY EXCLUDED
  * `_refs` stays fp32 `torch.cdist`. A bf16 matmul distance (||a||^2+||b||^2-2ab) suffers catastrophic
    cancellation -- measured 15.5% mean relative error in `rm`. Verified, rejected.
  * kNN -> positional references would change `rm` and therefore the METHOD. Out of scope.
  * water-filling unchanged (6.4% of compress; its `.any()` checks are inherently sequential).
"""
import torch
from kvpress.presses.base_press import BasePress
from kvpress.presses.snapkv_press import SnapKVPress
from pca_press import rotate_half, _refs
from varrate_press import waterfill


def _nref_analytic(L, stride, recent):
    """|{0, stride, 2*stride, ...} union {L-recent .. L-1}| -- exact integer math, NO device sync."""
    n_str = (L + stride - 1) // stride
    r = min(recent, L)
    if r <= 0:
        return n_str
    lo = L - r
    first = ((lo + stride - 1) // stride) * stride
    overlap = 0 if first > L - 1 else ((L - 1 - first) // stride + 1)
    return n_str + r - overlap


class VarRateFastPress(BasePress):
    def __init__(self, bases_path, target_kr=0.20, stride=16, knn=4, recent=64, rmin=16, window=64, qbits=16,
                 compute_dtype=torch.bfloat16):
        self.bases_path = bases_path; self.bases = None; self._gpu = {}
        self.target_kr = target_kr; self.stride = stride; self.knn = knn; self.recent = recent; self.rmin = rmin
        self.qbits = qbits; self.compute_dtype = compute_dtype
        self.snap = SnapKVPress(window_size=window); self.compression_ratio = 1.0 - target_kr
        self.measure_fp = False; self.fp = {}

    def _basis(self, l, device, dtype):
        key = (l, str(device), dtype)
        if key not in self._gpu:
            if self.bases is None:
                self.bases = torch.load(self.bases_path, map_location="cpu")
            self._gpu[key] = self.bases[l].to(device, dtype)                       # (a) cached, uploaded once
        return self._gpu[key]

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        l = module.layer_idx
        if self.bases is None:
            self.bases = torch.load(self.bases_path, map_location="cpu")
        B_, nkv, L, dh = keys.shape; Dh = nkv * dh; D = 2 * Dh
        if L < 128 or l not in self.bases: return keys, values
        DT = self.compute_dtype                                                    # (c)

        cos, sin = kwargs["position_embeddings"]
        c = cos[:, None].to(DT); s = sin[:, None].to(DT)
        kf = keys.to(DT)
        kpre = (kf * c - rotate_half(kf) * s)[0]                                   # UN-ROTATE -> pre-RoPE
        vp = values[0].to(DT)
        kv = torch.cat([kpre.permute(1, 0, 2).reshape(L, Dh), vp.permute(1, 0, 2).reshape(L, Dh)], -1)

        # `_refs` in fp32 ALWAYS: bf16 distance math suffers catastrophic cancellation (15.5% error in rm).
        rm32, ism = _refs(kv.float(), self.stride, self.knn)
        rm = rm32.to(DT)
        if self.recent > 0: ism[max(0, L - self.recent):] = True
        nref = _nref_analytic(L, self.stride, self.recent)                         # (b) no host sync
        coded = ~ism
        Vh = self._basis(l, keys.device, DT)
        maxr = Vh.shape[0]

        sal = self.snap.score(module, hidden_states, keys, values, attentions, kwargs)[0].mean(0)
        scd = sal[coded]; scn = (scd - scd.min()) / (scd.max() - scd.min() + 1e-6)
        Bdg = D * (self.target_kr * L - nref)
        # NOTE: do NOT upcast scn. SnapKV's scores are bf16, so the reference runs water-filling in bf16.
        # An earlier version wrote waterfill(scn.float(), ...) -- a different rank allocation, which broke the
        # fp32 "bit-identical" control (musique +0.10, gov -0.07). Keep scn's dtype exactly as the reference does.
        rc = waterfill(scn, Bdg, self.rmin, maxr)                                  # unchanged

        if self.measure_fp:
            self.fp[l] = dict(L=int(L), D=int(D), nref=int(nref), coded=int(scn.numel()), knn=int(self.knn),
                              sum_r=float(rc.sum().item()), budget=float(Bdg), maxr=int(maxr), qbits=int(self.qbits),
                              r_min=float(rc.min().item()), r_max=float(rc.max().item()))

        rvec = torch.zeros(L, device=keys.device, dtype=torch.float32); rvec[coded] = rc.float()
        cproj = (kv - rm) @ Vh.T
        M = (torch.arange(maxr, device=keys.device)[None] < rvec[:, None]).to(DT)
        kvh = rm + (cproj * M) @ Vh; kvh[ism] = kv[ism]
        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s)
        return kh.to(keys.dtype), vh.to(values.dtype)
