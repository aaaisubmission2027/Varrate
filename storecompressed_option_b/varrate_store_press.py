"""
VarRateStorePress -- OPTION B: store the COMPRESSED representation, reconstruct on the fly.

WHY THIS EXISTS
---------------
The paper's codec (KV_compression/src/varrate_press.py) reconstructs the FULL post-RoPE kh, vh inside
compress() and hands them to KVPress, which stores them in the cache. So the RESIDENT cache is full-size
and measured peak GPU memory never drops -- only kv_MB (an analytical footprint) is reported. This is
reviewer weakness #1 ("no realized runtime memory win").

This module builds the representation a store-compressed cache would actually hold:
    exact kv[ism]                       (nref x D)        -- anchor + recent tokens, kept exact
    per-coded-token coefficients        (sum_t r_t)       -- packed to r_t, ragged
    knn anchor-indices                  (coded x knn)     -- to recompute the anchor mean rm
    ranks (per coded token), index maps                   -- small integer side-info
plus the shared per-layer basis Vh (model-side, GPU-resident once -- same convention as the paper: the
basis is model-side and not charged to the per-sequence cache).

It MEASURES that representation's resident bytes, RECONSTRUCTS the full kh, vh from it, and records
max|delta| against the paper's reconstruct-in-place output.

BIT-IDENTITY (the load-bearing claim):
  The reconstruction replays the parent's exact numerical operations on the exact same intermediates:
    * ranks_coded is taken from the parent's own mask count M.sum(1) (NOT truncation of the float rank),
      so the kept-coefficient set is identical.
    * reconstruction uses the SAME [L, maxr] @ [maxr, D] GEMM shape as the parent (not a [C, maxr] GEMM),
      so cuBLAS picks the same kernel and the same reduction order.
  => at store_dtype = fp32 the reconstructed kh, vh are BIT-IDENTICAL to reconstruct-in-place (max|delta|=0),
     so the accuracy of Tables 1-3 transfers unchanged, NO rerun.
  At store_dtype = fp16 (the ~20% footprint the paper claims) BOTH the coefficients AND the exact tokens are
  rounded to fp16; the resulting delta is MEASURED, not assumed (and may be 0 after the final bf16 cast).

ISOLATION: this file does NOT modify anything in KV_compression. It imports the paper's codec read-only.
"""
import torch

# --- paper codec, imported READ-ONLY (put KV_compression/src on sys.path from the driver) ---
from varrate_press import VarRatePress, waterfill          # the codec + water-filling (unchanged)
from pca_press import rotate_half                           # exact RoPE-inverse helper the codec uses


def _bytes(*tensors):
    """Payload bytes of a set of tensors (element_size * numel), skipping None."""
    return int(sum(t.element_size() * t.nelement() for t in tensors if t is not None))


class VarRateStorePress(VarRatePress):
    """
    Drop-in subclass of the paper codec. compress() still returns the FULL kh, vh (so the model runs and
    accuracy is unchanged), but it ALSO:
      (1) mirrors the parent's intermediates (cproj, rvec, rm, ism) -- see the MIRROR block, kept in sync
          with varrate_press.py:58-89 and cross-checked against the real parent when cross_check=True,
      (2) packs the store-compressed representation and records its measured payload bytes in self.fp[l],
      (3) reconstructs kh, vh from that packed representation and records max|delta| vs the parent in
          self.delta[l], and stashes the packed rep in self.store[l] for the peak-memory driver.
    """

    def __init__(self, *args, store_dtype=torch.float16, cross_check=False, keep_store=True, **kw):
        super().__init__(*args, **kw)
        self.store_dtype = store_dtype
        self.cross_check = cross_check          # if True, also run the real parent and assert kh/vh match
        self.keep_store = keep_store            # keep packed reps resident (needed by the peak driver)
        self.fp = {}                            # layer -> footprint dict (payload bytes)
        self.delta = {}                         # layer -> (max|dk|, max|dv|) store-reconstruct vs in-place
        self.store = {}                         # layer -> packed representation (tensors) + geometry
        self.idx_dtype = torch.int16            # anchor indices at 2 bytes, matching the paper's 2*coded*knn term
        self._gpu_bases = {}                    # (l, device) -> fp32 basis on GPU, cached ONCE (no re-upload)
        self._cs = None                         # (cos, sin) RoPE tables -- identical across layers, stored once

    # ---- GPU-resident basis cache (fixes the per-call CPU->GPU re-upload) ----
    def _vh(self, l, device):
        key = (l, str(device))
        v = self._gpu_bases.get(key)
        if v is None:
            v = self.bases[l].to(device, torch.float32).contiguous()
            self._gpu_bases[key] = v
        return v

    def free_gpu_bases(self):
        """Release the cached GPU bases (the driver calls this before the reconstruct-in-place measurement,
        which does not need the basis at decode time)."""
        self._gpu_bases.clear()

    # -------- packing / unpacking of the ragged per-token coefficients --------
    @staticmethod
    def _pack_coeffs(cproj_coded, ranks, maxr):
        """cproj_coded [C, maxr] fp32, ranks [C] int -> flat [sum r] (row-major first-r_t of each row)."""
        mask = torch.arange(maxr, device=cproj_coded.device)[None] < ranks[:, None]
        return cproj_coded[mask], mask

    @staticmethod
    def _unpack_coeffs(flat, ranks, C, maxr, device, dtype=torch.float32):
        """flat [sum r] -> cproj_coded [C, maxr] with the first r_t of each row filled, rest zero."""
        mask = torch.arange(maxr, device=device)[None] < ranks[:, None]
        out = torch.zeros(C, maxr, device=device, dtype=dtype)
        out[mask] = flat.to(dtype)
        return out

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        self._load()
        l = module.layer_idx
        B_, nkv, L, dh = keys.shape
        Dh = nkv * dh
        D = 2 * Dh
        if L < 128 or l not in self.bases:
            return keys, values

        # ================= MIRROR of varrate_press.py:58-89 (keep in sync) =================
        cos, sin = kwargs["position_embeddings"]
        c = cos[:, None].float()
        s = sin[:, None].float()
        kf = keys.float()
        kpre = (kf * c - rotate_half(kf) * s)[0]                                   # un-rotate -> pre-RoPE [nkv,L,dh]
        vp = values[0].float()
        kv = torch.cat([kpre.permute(1, 0, 2).reshape(L, Dh),
                        vp.permute(1, 0, 2).reshape(L, Dh)], -1)                    # [L, D] pre-RoPE joint vector

        # _refs, but we ALSO keep nn (the knn anchor indices) which pca_press._refs does not return.
        rp = torch.arange(0, L, self.stride, device=kv.device)                     # anchor positions
        Rmat = kv[rp]                                                              # anchors [A, D]
        nn = torch.topk(torch.cdist(kv, Rmat), min(self.knn, Rmat.shape[0]),
                        largest=False).indices                                     # [L, knn] indices INTO Rmat
        rm = Rmat[nn].mean(1)                                                       # [L, D] local anchor mean (== _refs rm)
        ism = torch.zeros(L, dtype=torch.bool, device=kv.device)
        ism[rp] = True
        if self.recent > 0:
            ism[max(0, L - self.recent):] = True
        nref = int(ism.sum())
        coded = ~ism
        maxr = self.bases[l].shape[0]

        if self.signal == "random":
            g = torch.Generator(device=keys.device).manual_seed(l * 9973 + L)
            sal = torch.rand(L, device=keys.device, generator=g)
        else:
            sal = self.snap.score(module, hidden_states, keys, values, attentions, kwargs)[0].mean(0)
        scd = sal[coded]
        scn = (scd - scd.min()) / (scd.max() - scd.min() + 1e-6)
        Bdg = D * (self.target_kr * L - nref)
        if self.alloc == "fixed":
            K = max(0, min(int(round((Bdg - scn.numel() * self.rmin) / max(1, maxr - self.rmin))), scn.numel()))
            rc = torch.full_like(scn, float(self.rmin))
            if K > 0:
                rc[scn.topk(K).indices] = float(maxr)
        else:
            rc = waterfill(scn, Bdg, self.rmin, maxr)
        rvec = torch.zeros(L, device=keys.device)
        rvec[coded] = rc.float()
        Vh = self._vh(l, keys.device)                                              # [maxr, D] fp32, cached on GPU
        cproj = (kv - rm) @ Vh.T                                                    # [L, maxr] fp32 coefficients
        if self.qbits < 16:
            cproj = self._gwq(cproj, self.qbits)
        M = (torch.arange(maxr, device=keys.device)[None] < rvec[:, None]).float()  # [L, maxr] prefix mask
        kvh = rm + (cproj * M) @ Vh
        kvh[ism] = kv[ism]                                                          # exact tokens kept exact
        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s).to(keys.dtype)                        # reconstruct-in-place kh (paper output)
        vh = vh.to(values.dtype)
        # ================= end MIRROR =================
        self._cs = (c, s)                                                          # identical across layers; store once

        # optional: prove the MIRROR did not drift from the shipped codec
        if self.cross_check:
            kh_p, vh_p = VarRatePress.compress(self, module, hidden_states, keys, values, attentions, kwargs)
            assert torch.equal(kh, kh_p) and torch.equal(vh, vh_p), \
                f"MIRROR drifted from varrate_press.py at layer {l}"

        # -------------------- build + measure the STORE-COMPRESSED representation --------------------
        # ranks_coded comes from the PARENT'S OWN mask count (NOT int-truncation of the float rank), so the
        # stored coefficient set is exactly the set the parent multiplies by 1 in (cproj * M).
        ranks_coded = M.sum(1)[coded].to(torch.int32)                              # [C] exact kept count per coded token
        ism_pos = ism.nonzero(as_tuple=True)[0].to(torch.int32)                    # L-indices of exact tokens [nref]
        anchor_rows = torch.searchsorted(ism_pos.long(), rp)                        # rows of exact_kv that are anchors [A]
        assert torch.equal(ism_pos.long()[anchor_rows], rp), \
            "anchor positions are not a subset of the exact set (rp !subset ism) -- geometry invariant broken"
        cproj_coded = cproj[coded]                                                  # [C, maxr] fp32
        flat_coeffs, _ = self._pack_coeffs(cproj_coded, ranks_coded, maxr)         # [sum r] fp32

        sd = self.store_dtype
        exact_kv = kv[ism].to(sd).contiguous()                                      # [nref, D] stored at store dtype
        coeffs_store = flat_coeffs.to(sd).contiguous()                             # [sum r] stored at store dtype
        nn_coded = nn[coded].to(self.idx_dtype).contiguous()                       # [C, knn] anchor indices (2 bytes)

        # footprint (payload bytes). Paper charges: 2*sum_r (coeffs) + 2*nref*D (exact) + 2*coded*knn (indices).
        C = int(coded.sum())
        sum_r = int(ranks_coded.sum())
        paper_bytes = _bytes(coeffs_store, exact_kv) + int(nn_coded.element_size() * nn_coded.nelement())
        side_bytes = _bytes(ranks_coded, ism_pos, anchor_rows.to(torch.int32))
        full_bytes = _bytes(kh, vh)
        self.fp[l] = dict(D=D, L=L, nref=nref, coded=C, knn=self.knn, sum_r=sum_r, maxr=maxr,
                          paper_bytes=paper_bytes, side_bytes=side_bytes, full_bytes=full_bytes,
                          ratio=paper_bytes / max(1, full_bytes))

        # -------------------- reconstruct from the STORE and check bit-identity --------------------
        # out dtypes MUST match the reference kh, vh (keys/values dtype, e.g. bf16) or the delta is spurious.
        kh_s, vh_s = self._reconstruct(exact_kv, coeffs_store, nn_coded, ranks_coded,
                                       ism_pos, anchor_rows, coded, Vh, c, s, nkv, dh, Dh, D, L, maxr,
                                       out_kd=keys.dtype, out_vd=values.dtype)
        self.delta[l] = float((kh - kh_s).abs().max().item()), float((vh - vh_s).abs().max().item())

        if self.keep_store:
            self.store[l] = dict(exact_kv=exact_kv, coeffs=coeffs_store, nn_coded=nn_coded,
                                 ranks=ranks_coded, ism_pos=ism_pos, anchor_rows=anchor_rows,
                                 coded=coded, nkv=nkv, dh=dh, Dh=Dh, D=D, L=L, maxr=maxr,
                                 out_dtype=(keys.dtype, values.dtype))
        return kh, vh

    def _reconstruct(self, exact_kv, coeffs_store, nn_coded, ranks_coded,
                     ism_pos, anchor_rows, coded, Vh, c, s, nkv, dh, Dh, D, L, maxr,
                     out_kd, out_vd):
        """Rebuild the full post-RoPE kh, vh from ONLY the stored representation.

        Replays the parent's exact ops: anchor mean rm from the stored exact set, then the SAME
        [L, maxr] @ [maxr, D] GEMM the parent runs (full-L, not [C, maxr]) so the reduction order matches
        -> fp32 bit-identity by construction.
        """
        dev = exact_kv.device
        C = int(coded.sum())
        Rmat = exact_kv[anchor_rows.long()].float()                                # [A, D]  == kv[rp]
        rm_coded = Rmat[nn_coded.long()].mean(1)                                    # [C, D]  == rm[coded]
        cproj_coded = self._unpack_coeffs(coeffs_store.float(), ranks_coded, C, maxr, dev)   # [C, maxr]

        # full-L masked coefficient matrix == the parent's (cproj * M) exactly (exact rows are 0 there too,
        # because rvec = 0 on exact tokens), so the GEMM input and shape are identical to the parent's.
        coeffs_LM = torch.zeros(L, maxr, device=dev, dtype=torch.float32)
        coeffs_LM[coded] = cproj_coded
        rm_full = torch.zeros(L, D, device=dev, dtype=torch.float32)
        rm_full[coded] = rm_coded                                                   # exact rows overwritten below
        kvh = rm_full + coeffs_LM @ Vh                                              # [L, D] -- same op as parent
        kvh[ism_pos.long()] = exact_kv.float()                                      # exact tokens overwrite

        khp = kvh[:, :Dh].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        vh = kvh[:, Dh:].reshape(L, nkv, dh).permute(1, 0, 2)[None]
        kh = (khp * c + rotate_half(khp) * s).to(out_kd)
        return kh, vh.to(out_vd)

    def reconstruct_layer(self, l):
        """Public: reconstruct full kh, vh for layer l from self.store[l] (used by the peak-memory driver)."""
        S = self.store[l]
        Vh = self._vh(l, S["exact_kv"].device)
        c, s = self._cs
        out_kd, out_vd = S["out_dtype"]
        return self._reconstruct(S["exact_kv"], S["coeffs"], S["nn_coded"], S["ranks"],
                                 S["ism_pos"], S["anchor_rows"], S["coded"], Vh, c, s,
                                 S["nkv"], S["dh"], S["Dh"], S["D"], S["L"], S["maxr"],
                                 out_kd=out_kd, out_vd=out_vd)
