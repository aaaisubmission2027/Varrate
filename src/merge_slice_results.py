"""Merge per-slice results.json files back into one aggregate.

Slicing a sweep across SLURM jobs is safe for the numbers (see the WHY-SAFE notes in
scripts/run_ruler_slice.sh and scripts/run_rankcap_slice.sh) but not for results.json: each process
rebuilds that dict from scratch and dumps only the cells IT computed, so slices sharing one output
dir would clobber each other's aggregate. The per-cell artifacts (pred_*.json for RULER,
pex_*.json for the rank-cap sweep) are named per (config, ctxlen) / (tag, task) and never collide,
so only the aggregate needs reassembling.

Both files are two-level dicts -- {tag: {cell: payload}} -- so the merge is a two-level update.

CONFLICTS ARE FATAL, NOT LAST-WRITER-WINS. If two slices both computed the same (tag, cell) and
disagree, that is exactly the failure mode slicing is supposed to be audited for, and silently
keeping one of them would hide it. Identical duplicates are fine (re-running a cell is harmless
because every cell is deterministic).

Usage:
  python merge_slice_results.py OUT.json DIR [DIR ...]
"""
import json, os, sys


def load(d):
    p = os.path.join(d, "results.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(2)
    out_path, dirs = sys.argv[1], sys.argv[2:]

    merged, meta, conflicts, missing = {}, {}, [], []
    for d in dirs:
        r = load(d)
        if r is None:
            missing.append(d); continue
        for tag, cells in r.items():
            if tag == "_meta":
                meta[os.path.basename(d.rstrip("/"))] = cells        # keep every slice's self-description
                continue
            for cell, payload in cells.items():
                prev = merged.get(tag, {}).get(cell)
                if prev is not None and prev != payload:
                    conflicts.append((tag, cell, prev, payload, d))
                merged.setdefault(tag, {})[cell] = payload

    print(f"merged {len(dirs) - len(missing)}/{len(dirs)} slice dirs")
    for d in missing:
        print(f"  MISSING results.json: {d}")
    # the two sweeps name their score differently (pex uses "mean", RULER uses "micro_mean"), so pick
    # whichever is present rather than assuming one -- a display that silently prints None hides
    # exactly the coverage gaps this summary exists to show.
    def score(v):
        if not isinstance(v, dict): return v
        for k in ("mean", "micro_mean", "macro_mean"):
            if k in v: return v[k]
        return "?"

    for tag in sorted(merged):
        cells = merged[tag]
        print(f"  {tag:26} {len(cells)} cells: "
              + "  ".join(f"{c}={score(cells[c])}" for c in sorted(cells)))

    if conflicts:
        print(f"\nFATAL: {len(conflicts)} cell(s) computed twice with DIFFERENT values -- slices are "
              f"not reproducing each other, which is the one thing slicing must not do:")
        for tag, cell, a, b, d in conflicts:
            print(f"  {tag} / {cell}: {a} vs {b} (from {d})")
        sys.exit(1)

    merged["_meta_per_slice"] = meta
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(merged, open(out_path, "w"), indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
