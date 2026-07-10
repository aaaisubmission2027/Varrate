"""KVzip with a pinned tail window — the FAIR query-aware control.

Why this exists
---------------
Our query-aware harness appends the question to the context, so the question sits *inside* the
compressed region. SnapKV (and therefore VarRate, which reuses SnapKV's score) pins that region:

    snapkv_press.py:103   scores = F.pad(scores, (0, self.window_size), value=scores.max().item() + 1)

KVzip protects only the first `n_sink=4` tokens:

    kvzip_press.py:244    self.score_val[..., : self.n_sink] = 1.0

so it can evict the very question it is about to be asked. Measured on Qwen, KVzip scores *higher*
once the question leaves the compressed region (+4.58 passage, +2.28 musique, +2.29 qasper) — a
systematic penalty, not noise. Comparing VarRate to unpinned KVzip in the query-aware regime is
therefore running KVzip outside its regime: the exact criticism we levelled at Palu.

This subclass gives KVzip the *same* protection SnapKV grants itself, and nothing more.

Budget is unchanged. `compress_post` prunes exactly `int(score_val.numel() * compression_ratio)`
entries either way; pinning only changes *which* entries, never *how many*. Footprint is identical
to plain KVzip by construction (asserted in the bench).

Placement: the pin must run AFTER scoring, because kvzip_press.py:350 *assigns* into score_val
(`self.score_val[layer_idx][..., start:end] = scores`) and would clobber a pin set in prepare().
The n_sink pin survives only because those indices precede start_idx = prefix_length.

Value: scores are `softmax(...).amax(...)` ∈ [0, 1], so any value > 1 is an unreachable maximum. We
use max()+1 to mirror SnapKV exactly.
"""
from dataclasses import dataclass

import torch
from transformers import PreTrainedModel

from kvpress.presses.kvzip_press import KVzipPress


@dataclass
class KVzipPinPress(KVzipPress):
    """KVzip + a pinned trailing window, matching SnapKV's `window_size` protection.

    window : int, default=64
        Number of trailing context tokens that are never evicted. 64 == SnapKVPress.window_size,
        so VarRate/SnapKV/KVzip-pin all protect an identical suffix.
    """

    window: int = 64

    def compress_post(self, model: PreTrainedModel):
        if self.compression_ratio > 0 and self.window > 0:
            ctx_len = self.score_val.shape[-1]
            n_layer, bsz, n_kv, _ = self.score_val.shape

            # Guard: the pin must not consume so much of the cache that the requested budget is
            # unreachable. Per layer we must still be able to evict n_pruned entries from the
            # UNPINNED pool. This fires only on pathologically short contexts.
            keep = min(self.window, ctx_len)
            n_pruned_max = int(self.score_val.numel() * self.compression_ratio)
            unpinned_per_layer = bsz * n_kv * (ctx_len - keep)
            assert unpinned_per_layer * n_layer >= n_pruned_max, (
                f"pin window={keep} too large for ctx_len={ctx_len} at ratio="
                f"{self.compression_ratio}: only {unpinned_per_layer * n_layer} evictable vs "
                f"{n_pruned_max} required"
            )

            # Unreachable maximum -> never selected by the bottom-k eviction. Mirrors
            # snapkv_press.py:103 (`scores.max() + 1`).
            self.score_val[..., -keep:] = self.score_val.max() + 1

        return super().compress_post(model)
