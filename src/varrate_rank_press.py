"""VarRateRankPress -- R (basis-rank cap) ablation (tab:rankcap / app:rankcap). Every VarRate
hyperparameter is ablated except R (the basis rank, fixed at 1024 = maxr in VarRatePress.compress,
taken from self.bases[l].shape[0]). This sweeps R directly.

Canonical port of the ablation branch src/varrate_rank_press.py, re-based onto the sha-pinned
code/varrate_press.py (audit R4: the original was verbatim against that src/ variant -- fisher/log_ranks,
no measure_fp). `compress()` below is a VERBATIM copy of code/varrate_press.py::VarRatePress.compress
(incl. the measure_fp block) with exactly the TWO rank-ablation edits, marked `# === RANK ABLATION ===`:
the maxr cap and the matching Vh slice. Every other line is byte-identical, so any accuracy delta is
attributable solely to the rank cap.

  R < 1024 : sliced from the TOP `maxrank` rows of the already-calibrated basis (SVD right-singular
             vectors, decreasing explained variance) -> the exact basis INSTANCE behind every other
             VarRate number, just fewer rows. No fresh calibration -> no table-collision risk.
  R = 1024 : min(1024, 1024) = 1024 = the full stored basis -> a mathematical NO-OP that must reproduce
             the default VarRate KR20 numbers exactly (a free internal consistency check).
  R = 2048 : = D = 2*G*d_h on Llama (full joint rank, "no cap"). pca_bases_llama31.pt stores only 1024
             rows/layer, so this arm needs a SEPARATE basis calibrated with CALIB_MAXRANK=2048 on the
             SAME data/config; scripts/verify_rank2048_basis.py asserts its top-1024 subspace matches the
             original before it is trusted.

Guard (audit R2b): the canonical parent has no _fisher_score, so this subclass supports the plain-parent
signals only (mass/random). fisher/shuffle/position live in their own subclasses; requesting them here
FAILS loudly rather than crashing inside compress with an AttributeError.
"""
from varrate_press import VarRatePress, waterfill
from pca_press import rotate_half, _refs
import torch


class VarRateRankPress(VarRatePress):
    def __init__(self, *args, maxrank=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.signal in ("mass", "random"), (
            f"VarRateRankPress supports mass/random only (canonical parent has no fisher), got "
            f"signal={self.signal!r}")
        self.maxrank = maxrank                                                    # None -> no cap beyond the stored basis (== VarRatePress)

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
        nref = int(ism.sum()); coded = ~ism
        # === RANK ABLATION edit 1/2 (was: maxr = self.bases[l].shape[0]) ===
        maxr = self.bases[l].shape[0] if self.maxrank is None else min(self.maxrank, self.bases[l].shape[0])
        # === end edit 1/2 ===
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
        # === RANK ABLATION edit 2/2 (was: Vh = self.bases[l].to(...)) ===
        Vh = self.bases[l][:maxr].to(keys.device, torch.float32)                   # sliced to top-maxr rows
        # === end edit 2/2 ===
        cproj = (kv - rm) @ Vh.T                                                   # [L, maxr]
        if self.qbits < 16: cproj = self._gwq(cproj, self.qbits)                   # compose: quantize the low-rank coefficients
        M = (torch.arange(maxr, device=keys.device)[None] < rvec[:, None]).float()
        kvh = rm + (cproj * M) @ Vh; kvh[ism] = kv[ism]
        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s).to(keys.dtype)
        return kh, vh.to(values.dtype)
