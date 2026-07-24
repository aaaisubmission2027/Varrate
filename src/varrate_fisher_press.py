"""VarRateFisherPress — 2nd-order signal ablation (tab:qwensig / §app:signal-gen).

Canonical port of the fisher signal from the ablation branch src/varrate_press.py, packaged as a guarded
subclass (same pattern as varrate_control_press.py) so the sha-pinned code/varrate_press.py stays
untouched: `compress()` is a VERBATIM copy of code/varrate_press.py::VarRatePress.compress (incl. the
measure_fp block) with exactly ONE inserted branch (marked `# === FISHER ===`); `_ghalf`/`_fisher_score`
are byte-identical to that implementation, so canonical reruns are directly comparable to
logs/fisher_qw_20100205.out and logs/abl_fisher_bfxa_*.out.

signal="fisher": second-order output-sensitivity salience, adapted from the companion thesis's closed-form
Fisher metric (kv-cache-fisher-thesis/phase11_fisher_metric.py) c_m = sum_n a_mn^2 * ||W_O(v_n - obar_m)||^2.
That formula scores QUERIES (to build a basis-whitening matrix, offline). Here we reindex the same double
sum to score KEYS instead -- c_n = sum_m a_mn^2 * ||W_O(v_n - obar_m)||^2 over the SnapKV obs-window queries
m -- giving a per-token importance for rank allocation: a token matters only if it's attended to (a^2) AND
its value is distinctive vs. the local attention-weighted mean, through the output projection. Pure
forward-pass, no backward pass / labels needed, so it stays training-free like the rest of VarRate.

The __init__ guard exists because the canonical VarRatePress silently maps unknown signals to "mass"
(the real method) -- an unported "fisher" would have silently run mass under fisher's tag and the
robustness claim would be vacuous. Constructing this class with anything but signal="fisher" FAILS.
"""
import torch
from varrate_press import VarRatePress, waterfill
from pca_press import rotate_half, _refs


class VarRateFisherPress(VarRatePress):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.signal == "fisher", (
            f"VarRateFisherPress is ONLY for the fisher signal, got signal={self.signal!r}; "
            f"use VarRatePress for mass/random, VarRateControlPress for shuffle/position")
        self.window = self.snap.window_size                                      # canonical parent doesn't store it; fisher needs the obs-window length
        self._gh = {}                                                            # per-layer cached G^{1/2} = (W_O^T W_O)^{1/2}

    @staticmethod
    def _ghalf(module, nh, dh):
        """Per-(query)-head PSD square-root of the output-projection Gram matrix, G_h = W_O,h^T W_O,h,
        so ||W_O x||^2 == x^T G_h x == ||G_h^{1/2} x||^2 -- lets us weight value-distinctiveness by G^{1/2}
        instead of materializing W_O's full [hid, nh*dh] matmul per token. Same construction as the thesis's
        Ghalf (phase11_fisher_metric.py:66-74), computed on the fly from the model's own weights (no
        offline calibration needed for this signal)."""
        Wo = module.o_proj.weight.detach().float()                               # [hid, nh*dh]
        WoT = Wo.t().reshape(nh, dh, -1)                                          # [nh, dh, hid] head-major
        G = torch.einsum('hdc,hec->hde', WoT, WoT)                               # G_h = W_O,h^T W_O,h  [nh,dh,dh]
        lam, U = torch.linalg.eigh(G); lam = lam.clamp_min(0)
        return torch.einsum('hdj,hj,hej->hde', U, lam.sqrt(), U).contiguous()    # G^{1/2}

    def _fisher_score(self, module, hidden_states, keys, values, cos, sin):
        """Per-key output-sensitivity salience c_n = sum_m a_mn^2 * ||v_n - obar_m||^2_G over the SnapKV
        obs-window queries m (GQA-aware: keys/values are repeated across each kv-head's query-head group,
        each with its own W_O slice). Uses the identity ||v_n-obar_m||^2_G = ||u_n||^2 - 2 u_n.ubar_m +
        ||ubar_m||^2 (u = G^{1/2} v) to avoid materializing a [heads,W,L,dh] difference tensor."""
        l = module.layer_idx; _, nkv, L, dh = keys.shape
        nh = module.q_proj.weight.shape[0] // dh; Gq = max(1, nh // nkv); W = min(self.window, L)
        if l not in self._gh: self._gh[l] = self._ghalf(module, nh, dh)
        Gh = self._gh[l].to(keys.device)                                         # [nh,dh,dh]
        hs = hidden_states[:, -W:, :]
        q = module.q_proj(hs).float().view(1, W, nh, dh).transpose(1, 2)         # [1,nh,W,dh]
        cw = cos[:, -W:][:, None].float(); sw = sin[:, -W:][:, None].float()     # [1,1,W,dh]
        q = q * cw + rotate_half(q) * sw                                         # RoPE (post-RoPE keys need matching q)
        k = keys.float().repeat_interleave(Gq, dim=1)                            # [1,nh,L,dh] post-RoPE keys, broadcast to query heads
        v = values.float().repeat_interleave(Gq, dim=1)                          # [1,nh,L,dh]
        a = (q @ k.transpose(-1, -2)) / (dh ** 0.5)
        a[..., -W:] = float("-inf")                                              # window can't attend to (score) itself
        a = a.softmax(-1).nan_to_num()                                           # [1,nh,W,L]
        u = torch.einsum('bhnd,hed->bhne', v, Gh)                                # G^{1/2} v_n            [1,nh,L,dh]
        unorm = (u * u).sum(-1)                                                  # ||u_n||^2              [1,nh,L]
        ubar = torch.einsum('bhmn,bhnd->bhmd', a, u)                             # G^{1/2} obar_m         [1,nh,W,dh]
        ubarn = (ubar * ubar).sum(-1)                                            # ||obar_m||^2           [1,nh,W]
        A2 = a * a
        S0 = A2.sum(-2)                                                          # sum_m a_mn^2                    [1,nh,L]
        S2 = torch.einsum('bhmn,bhm->bhn', A2, ubarn)                            # sum_m a_mn^2 ||obar_m||^2       [1,nh,L]
        T = torch.einsum('bhmn,bhmd->bhnd', A2, ubar)                            # sum_m a_mn^2 obar_m             [1,nh,L,dh]
        cross = (u * T).sum(-1)                                                  # u_n . (sum_m a_mn^2 obar_m)     [1,nh,L]
        c = (unorm * S0 - 2 * cross + S2).clamp_min(0)                           # c_n per head                    [1,nh,L]
        return c.mean(dim=(0, 1))                                                # avg over batch + heads -> [L]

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
        # === FISHER (only inserted branch; everything else is verbatim VarRatePress.compress) ===
        elif self.signal == "fisher":                                             # 2nd-order: attention-mass^2 x value-distinctiveness
            sal = self._fisher_score(module, hidden_states, keys, values, cos, sin)
        # === end FISHER ===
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
