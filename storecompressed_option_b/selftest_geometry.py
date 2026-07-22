"""
selftest_geometry.py -- validates the store/reconstruct GEOMETRY on synthetic tensors (CPU, no model, no kvpress).

It exercises exactly the logic that could have a bug:
  - ranks derived from the parent's mask count M.sum(1) over FRACTIONAL water-filling ranks (NOT int-truncation),
  - ragged coefficient packing/unpacking to r_t per coded token,
  - recomputing the anchor mean rm from the STORED exact set + knn indices,
  - reconstruction via the SAME [L, maxr] @ [maxr, D] GEMM shape the parent uses.

It reproduces the codec's reconstruct-in-place math (kvh = rm + (cproj*M) @ Vh; kvh[ism] = kv[ism]) and asserts
the store path is BIT-IDENTICAL at fp32. If this passes, the packing/rank/rm/GEMM math is correct; the full press
then only adds the RoPE un-rotate/re-rotate (taken verbatim from the paper codec) and the SnapKV salience.

Run: python selftest_geometry.py   (any env with torch; CPU is fine)
"""
import torch

torch.manual_seed(0)


def build(L=512, Dh=64, stride=16, knn=4, recent=64, maxr=128, rmin=16, kr=0.20):
    D = 2 * Dh
    kv = torch.randn(L, D, dtype=torch.float32)
    Vh = torch.linalg.qr(torch.randn(D, maxr))[0].T.contiguous()   # [maxr, D] orthonormal rows (like the PCA basis)

    rp = torch.arange(0, L, stride)
    Rmat = kv[rp]
    nn = torch.topk(torch.cdist(kv, Rmat), min(knn, Rmat.shape[0]), largest=False).indices   # [L, knn]
    rm = Rmat[nn].mean(1)                                                                     # [L, D]
    ism = torch.zeros(L, dtype=torch.bool); ism[rp] = True
    if recent > 0:
        ism[max(0, L - recent):] = True
    coded = ~ism
    nref = int(ism.sum()); C = int(coded.sum())

    # FRACTIONAL per-coded-token ranks (like waterfill output) -> exercises the mask-count path.
    rc = (rmin + torch.rand(C) * (0.30 * maxr)) + 0.37                          # deliberately non-integer
    rc = rc.clamp(rmin, maxr)
    rvec = torch.zeros(L); rvec[coded] = rc                                     # exact rows stay 0

    cproj = (kv - rm) @ Vh.T                                                    # [L, maxr]
    return dict(kv=kv, Vh=Vh, rp=rp, nn=nn, rm=rm, ism=ism, coded=coded,
                nref=nref, C=C, rvec=rvec, cproj=cproj, D=D, L=L, maxr=maxr)


def reconstruct_in_place(g):
    """The paper's math: M = (arange < rvec); kvh = rm + (cproj*M) @ Vh; kvh[ism] = kv[ism]."""
    L, maxr = g["L"], g["maxr"]
    M = (torch.arange(maxr)[None] < g["rvec"][:, None]).float()
    kvh = g["rm"] + (g["cproj"] * M) @ g["Vh"]
    kvh[g["ism"]] = g["kv"][g["ism"]]
    return kvh


def store_and_reconstruct(g, store_dtype=torch.float32):
    """Pack the compressed rep, then rebuild kvh from ONLY the stored tensors, matching the parent GEMM shape."""
    L, D, maxr = g["L"], g["D"], g["maxr"]
    coded, ism = g["coded"], g["ism"]

    # ---- ranks from the parent's own mask count (NOT int-truncation) ----
    M = (torch.arange(maxr)[None] < g["rvec"][:, None])
    ranks_coded = M.sum(1)[coded].to(torch.int32)                              # [C]

    # ---- pack (store) ----
    ism_pos = ism.nonzero(as_tuple=True)[0]
    anchor_rows = torch.searchsorted(ism_pos, g["rp"])                         # rows of exact_kv that are anchors
    assert torch.equal(ism_pos[anchor_rows], g["rp"]), "rp !subset ism"
    cproj_coded = g["cproj"][coded]
    mask_pack = torch.arange(maxr)[None] < ranks_coded[:, None]                # [C, maxr] == M[coded]
    flat = cproj_coded[mask_pack].to(store_dtype)                             # [sum r]
    exact_kv = g["kv"][ism].to(store_dtype)
    nn_coded = g["nn"][coded]

    # ---- unpack (reconstruct), matching the parent's [L, maxr] @ [maxr, D] GEMM ----
    C = int(coded.sum())
    Rmat = exact_kv[anchor_rows].float()
    rm_coded = Rmat[nn_coded].mean(1)                                          # [C, D]  == rm[coded]
    cproj_full = torch.zeros(C, maxr); cproj_full[mask_pack] = flat.float()
    coeffs_LM = torch.zeros(L, maxr); coeffs_LM[coded] = cproj_full            # == (cproj*M) exactly
    rm_full = torch.zeros(L, D); rm_full[coded] = rm_coded
    kvh = rm_full + coeffs_LM @ g["Vh"]
    kvh[ism_pos] = exact_kv.float()
    sum_r = int(ranks_coded.sum())
    return kvh, dict(sum_r=sum_r, nref=g["nref"], C=C, D=D)


def main():
    for L in (256, 512, 1024):
        g = build(L=L)
        ref = reconstruct_in_place(g)

        kvh32, meta = store_and_reconstruct(g, torch.float32)
        d32 = (ref - kvh32).abs().max().item()

        kvh16, _ = store_and_reconstruct(g, torch.float16)
        d16 = (ref - kvh16).abs().max().item()

        full_bytes = 2 * L * g["D"]                                            # fp16 full cache
        comp_bytes = 2 * meta["sum_r"] + 2 * meta["nref"] * meta["D"] + 2 * meta["C"] * 4   # coeffs+exact+knn(int16)
        print(f"L={L:5d} | fractional-rank geometry: max|Δ| fp32={d32:.2e} (must be 0)  fp16={d16:.2e} (rounding)"
              f" | footprint {100*comp_bytes/full_bytes:.1f}% of full")
        assert d32 == 0.0, f"fp32 store path is NOT bit-identical at L={L} (max|Δ|={d32}) -- packing/rank/GEMM bug"
    print("\nPASS: store/reconstruct is bit-identical at fp32 (fractional ranks, matched GEMM shape). Math is correct.")


if __name__ == "__main__":
    main()
