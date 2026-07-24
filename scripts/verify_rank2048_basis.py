"""Sanity check for the R-ablation's R=2048 arm (tab:rankcap): pca_bases_llama31_r2048.pt is a SEPARATE
calibration run (CALIB_MAXRANK=2048, same CALIB_TASKS/CALIB_SLICE defaults as the original), needed
because pca_bases_llama31.pt stores only the top 1024 rows/layer. SVD on the same input is deterministic,
so if this is really "the same calibration basis, extended" -- not a fresh instance landing in a
different place -- rows [0:1024] of the new file must span the SAME subspace as pca_bases_llama31.pt.

AUDIT R3 FIX: the original compared per-ROW cosine similarity, but the docstring promised "subspace
alignment", and those differ: when two singular values are near-degenerate, SVD can return an arbitrary
ROTATION within that eigenspace -- the subspace matches perfectly yet individual rows do not, so per-row
cosine can dip below threshold and FALSELY abort a correct basis. This computes true principal-angle
alignment: for orthonormal row-bases Vo, Ve (SVD right-singular vectors are orthonormal), the singular
values of Vo @ Ve^T are the cosines of the principal angles between the two subspaces; all == 1.0 iff the
subspaces coincide. The smallest is the worst-aligned direction (cos of the largest principal angle).
Per-row cosine is still printed as a secondary diagnostic.

Also asserts the extended basis actually HAS more rows than the original (audit R1 guard): if
calibrate_pca silently ignored CALIB_MAXRANK, the "extended" file would have only 1024 rows and the
R=2048 arm would degenerate to R=1024 while this check still passed -- so we require ext.rows > orig.rows.

Usage: python verify_rank2048_basis.py <original.pt> <extended.pt>
Exits nonzero (and the calling SLURM script aborts) if any layer's top-1024 subspace doesn't match, or
if the extended basis was not actually extended.
"""
import sys, torch

orig_path, ext_path = sys.argv[1], sys.argv[2]
orig = torch.load(orig_path, map_location="cpu", weights_only=False)
ext = torch.load(ext_path, map_location="cpu", weights_only=False)

assert set(orig.keys()) == set(ext.keys()), "layer sets differ"
worst_sub, worst_row = 1.0, 1.0
n_extended = 0
for l in sorted(orig.keys()):
    Vo = orig[l].float()                                  # [r0, D] orthonormal rows (SVD right-sing vecs)
    r0 = Vo.shape[0]
    if ext[l].shape[0] > r0: n_extended += 1              # R1 guard: was it actually extended?
    Ve = ext[l][:r0].float()                              # top-r0 rows of the extended basis
    assert Ve.shape == Vo.shape, f"layer {l}: shape mismatch {Vo.shape} vs {Ve.shape}"
    # TRUE subspace alignment: singular values of the cross-gram are cos(principal angles)
    sv = torch.linalg.svdvals(Vo @ Ve.T)                  # [r0]; all 1.0 iff subspaces coincide
    m_sub = sv.min().item(); worst_sub = min(worst_sub, m_sub)
    # secondary: per-row cosine (sign-invariant) -- informative, NOT the gate
    m_row = ((Vo * Ve).sum(-1).abs() / (Vo.norm(dim=-1) * Ve.norm(dim=-1) + 1e-12)).min().item()
    worst_row = min(worst_row, m_row)
    print(f"layer {l:2d}: subspace min cos(angle) = {m_sub:.6f}  (per-row min cos = {m_row:.6f})", flush=True)

print(f"WORST_SUBSPACE_COS={worst_sub:.6f}  WORST_ROW_COS={worst_row:.6f}  layers_extended={n_extended}/{len(orig)}", flush=True)
if n_extended != len(orig):
    print(f"VERIFY_FAILED: extended basis was NOT extended on {len(orig)-n_extended} layer(s) -- calibrate_pca "
          f"likely ignored CALIB_MAXRANK (audit R1). The R=2048 arm would silently degenerate to R=1024.",
          flush=True)
    sys.exit(1)
if worst_sub < 0.999:
    print("VERIFY_FAILED: extended basis does NOT span the original's top-1024 subspace -- do not use for "
          "the R=2048 arm (this would be a table-collision, a fresh instance in a different place). Investigate.",
          flush=True)
    sys.exit(1)
print("VERIFY_OK: extended basis reproduces pca_bases_llama31.pt's top-1024 subspace AND has more rows -- "
      "same calibration instance, genuinely extended.", flush=True)
