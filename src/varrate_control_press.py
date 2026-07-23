"""VarRateControlPress — negative controls for the salience-guided-allocation claim (tab:controls).

Canonical port of the branch author's src/varrate_control_press.py (the ablation branch), re-based onto the CANONICAL
sha-pinned parent `code/varrate_press.py` so the verbatim claim below is true against the reference the
paper ships: `compress()` is a VERBATIM copy of code/varrate_press.py::VarRatePress.compress (incl. the
measure_fp block) with exactly ONE inserted block (marked `# === CONTROL ===`). The original's copy was
verbatim against that src/ variant instead (fisher branch present, measure_fp absent, log_ranks added) —
behaviorally equivalent for these controls, but the provenance claim was imprecise. Control math and
SEEDS are byte-identical to that run (randperm seeded l*6151+L; same position profile), so canonical
reruns are directly comparable to logs/ctrl_{llama,qwen}_*.out.

Two controls, both at matched budget (identical `_refs`/recent/basis/waterfill as the real method):

  signal="shuffle"  — compute the REAL SnapKV attention-mass salience, then PERMUTE it across coded tokens.
                      This holds the per-token rank MARGINAL distribution exactly fixed (same multiset of
                      scn values -> waterfill emits the same rank multiset) but destroys the salience->token
                      ALIGNMENT. If VarRate ties this, allocation *shape* is all that matters and the content
                      signal is inert; if VarRate >> this, content-alignment is doing real work.
                      (Distinct from signal="random", which is uniform noise and changes the rank marginal too.)

  signal="position" — allocate rank by a pure recency+attention-sink positional profile (rising toward the
                      doc end + a bump over the first ~1% of tokens), IGNORING content. This is the strongest
                      "recency with extra steps" null. If VarRate ties this, the story reduces to position;
                      if VarRate >> this, salience is more than position.

The __init__ guard exists because VarRatePress silently maps unknown signals to "mass" (the real method) —
a mislabeled control would be vacuous. Constructing this class with anything but shuffle/position FAILS.
"""
import torch
from varrate_press import VarRatePress, waterfill
from pca_press import rotate_half, _refs


class VarRateControlPress(VarRatePress):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.signal in ("shuffle", "position"), (
            f"VarRateControlPress is ONLY for the shuffle/position controls, got signal={self.signal!r}; "
            f"use VarRatePress for mass/random")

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
        # === CONTROL (only inserted block; everything else is verbatim VarRatePress.compress) ===
        if self.signal == "shuffle":                                               # permute salience across coded tokens: hold rank marginal, kill alignment
            g = torch.Generator(device=scn.device).manual_seed(l * 6151 + L)
            scn = scn[torch.randperm(scn.numel(), device=scn.device, generator=g)]
        elif self.signal == "position":                                            # recency + attention-sink profile only (content-free)
            pos = torch.nonzero(coded, as_tuple=True)[0].float()                   # original doc indices of coded tokens
            sink = torch.exp(-pos / max(1.0, 0.01 * L))                            # sink bump over first ~1% of positions
            scp = pos / max(1.0, L - 1.0) + sink                                   # recency (rises to doc end) + sink
            scn = (scp - scp.min()) / (scp.max() - scp.min() + 1e-6)
        # === end CONTROL ===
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
