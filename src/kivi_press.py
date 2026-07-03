"""KIVI-style KV-cache quantization press (accuracy reproduction) for the KVPress harness.

Reproduces KIVI (Liu et al., ICML 2024) for an apples-to-apples *accuracy* comparison in the
same pipeline as SnapKV / PCA / VarRate (same model, RoPE, prompt, scorer, greedy decoding):
  - KEYS  quantized PER-CHANNEL, grouped along the token axis  (keys have channel outliers)
  - VALUES quantized PER-TOKEN,   grouped along the channel axis
  - asymmetric (min/max) group-wise integer quantization at k_bits / v_bits
  - the most recent `residual` tokens are kept in fp16 (KIVI's streaming residual)
We quantize the cache as stored (post-RoPE) then DEQUANTIZE to simulate the quantization error;
the memory saving is the bit-width, reported as an effective KR (KIVI's compression is set by
bits, not a tunable rank fraction). We deliberately omit KIVI's custom CUDA packing kernels —
those are a latency optimization and do not affect accuracy.

Standard configs: KIVI-2 (k=v=2, eff. KR~0.19) and KIVI-4 (k=v=4, eff. KR~0.31).
"""
import torch
from kvpress.presses.base_press import BasePress


class KIVIPress(BasePress):
    def __init__(self, k_bits=2, v_bits=2, group_size=32, residual=128):
        self.k_bits = k_bits; self.v_bits = v_bits; self.group_size = group_size; self.residual = residual
        eff_bits = (k_bits + v_bits) / 2.0 + 1.0          # +1 bit/elem: fp16 min&max per group of 32
        self.eff_kr = eff_bits / 16.0                     # effective memory vs fp16 (long-context limit)
        self.compression_ratio = 1.0 - self.eff_kr        # for run-naming only

    @staticmethod
    def _gwqd(x, bits):                                   # asymmetric group-wise quant->dequant over last dim
        qmax = 2 ** bits - 1
        xmin = x.amin(-1, keepdim=True); xmax = x.amax(-1, keepdim=True)
        scale = (xmax - xmin).clamp_min(1e-6) / qmax
        q = ((x - xmin) / scale).round().clamp_(0, qmax)
        return q * scale + xmin

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        B, nkv, L, dh = keys.shape; gs = self.group_size; R = self.residual
        if L <= R + gs or dh % gs != 0:                   # too short / not groupable -> skip
            return keys, values
        n = ((L - R) // gs) * gs                          # quantized-token count (divisible by gs); rest fp16
        # keys: per-channel, grouped along tokens
        kf = keys.float()
        kk = kf[0, :, :n].permute(0, 2, 1).reshape(nkv, dh, n // gs, gs)
        kk = self._gwqd(kk, self.k_bits).reshape(nkv, dh, n).permute(0, 2, 1)
        kout = kf.clone(); kout[0, :, :n] = kk
        # values: per-token, grouped along channels
        vf = values.float()
        vv = vf[0, :, :n].reshape(nkv, n, dh // gs, gs)
        vv = self._gwqd(vv, self.v_bits).reshape(nkv, n, dh)
        vout = vf.clone(); vout[0, :, :n] = vv
        return kout.to(keys.dtype), vout.to(values.dtype)
