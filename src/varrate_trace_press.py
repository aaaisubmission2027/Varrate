"""VarRateTracePress — per-token rank/salience tracing for the floor ablation (tab:rmin, tab:aggfloor,
fig:decile, and the "0.0% at the floor" / "10-45x above" claims of App. app:floor).

Canonical port of the log_ranks machinery from the ablation branch src/varrate_press.py, packaged as a guarded
subclass (same pattern as varrate_control_press.py / varrate_fisher_press.py) so the sha-pinned
code/varrate_press.py stays untouched: `compress()` is a VERBATIM copy of
code/varrate_press.py::VarRatePress.compress (incl. the measure_fp block) with exactly ONE inserted block
(marked `# === TRACE ===`) that appends {layer, rvec, sal, coded} per forward pass -- byte-identical
fields to that dumps, so scripts/analyze_rank_dist.py consumes canonical and bfxa traces identically.

Why a subclass instead of a flag on VarRatePress: the paper's headline floor evidence (0.0% occupancy)
was previously unreproducible from the repo -- the trace code existed only in that src/ variant. Porting
it as an opt-in subclass keeps the accuracy-path press bit-identical to the sha-pinned reference while
making the evidence pipeline (trace -> analyze_rank_dist.py -> decile profile/floor stats) canonical.

Guard: tracing supports the plain-parent signals only (mass/random). The fisher/shuffle/position arms
live in their own subclasses; tracing them would require duplicating this block there -- fail loudly
rather than silently returning an empty trace.
"""
import torch
from varrate_press import VarRatePress, waterfill
from pca_press import rotate_half, _refs


class VarRateTracePress(VarRatePress):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.signal in ("mass", "random"), (
            f"VarRateTracePress traces the plain-parent signals only, got signal={self.signal!r}; "
            f"fisher/shuffle/position live in their own subclasses without trace support")
        self._rank_log = []                                                        # list of per-(layer, forward-pass) dicts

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
        # === TRACE (only inserted block; everything else is verbatim VarRatePress.compress) ===
        self._rank_log.append({"layer": l, "rvec": rvec.detach().float().cpu(),
                               "sal": sal.detach().float().cpu(), "coded": coded.detach().cpu()})
        # === end TRACE ===
        Vh = self.bases[l].to(keys.device, torch.float32)
        cproj = (kv - rm) @ Vh.T                                                   # [L, maxr]
        if self.qbits < 16: cproj = self._gwq(cproj, self.qbits)                   # compose: quantize the low-rank coefficients
        M = (torch.arange(maxr, device=keys.device)[None] < rvec[:, None]).float()
        kvh = rm + (cproj * M) @ Vh; kvh[ism] = kv[ism]
        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s).to(keys.dtype)
        return kh, vh.to(values.dtype)
