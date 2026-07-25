# NIAH needle-set variability — third seed (777), Llama

The controlled NIAH protocol fixes one needle set per seed, so a single seed cannot tell a real
length effect from a lucky draw. This is the third independent draw, at the two lengths the
dip/recovery claims involve. Jobs 20481325-27 (`NIAH_PHASE_SEED=777`, n=30/cell, 2-GPU shard,
canonical env, pinned haystack `43e65341`).

Submitted as three per-config slices rather than one job: the single-job version needed ~80 min,
over the 1h interactive wall, while three config slices are ~35-40 min each and ran immediately.

## The 64K dip reproduces on every seed, and `full` never moves

| 64K, KR20 | seed 1234 (n=75) | seed 5678 (n=75) | **seed 777 (n=30)** |
|---|---|---|---|
| full (uncompressed) | 98.7 | 100.0 | **100.0** |
| SnapKV | 48.0 | 53.3 | **53.3** |
| **VarRate** | 92.0 | 85.3 | **93.3** |

All three seeds recover to **100.0** at 128K for every method, and the uncompressed model shows no
length effect at all — so the dip is a property of compression, not of the model at length.

SnapKV's failures concentrate at depths 30/50 again (`0.0` / `0.0` at this seed), the same
recency signature as the other seeds: query-agnostic selection keeps the recent tail, so only
needles near the end survive.

Note the n here is 30/cell rather than 75; this arm is a variability check, and the powered
significance comes from the pooled dipcheck seeds (5678/9012) in `dipcheck_*.json`.
