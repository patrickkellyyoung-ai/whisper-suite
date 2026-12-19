"""MoE pruned-expert dead-slot skipper with per-layer expert counts.

After pruning, each layer keeps a different set of experts (see pruned_moe_loader for the
index format). The router may still emit a pruned expert id for a token, or a sentinel
(-1) for a slot it could not fill. Those are dead slots: running them wastes work and
gives nothing. This module turns a router output into a compact work list that contains
only live slots:

  * a slot is live when its expert id is in range and the layer keeps that expert;
  * dead slots are dropped; the surviving weights are renormalised per token, so a token
    with at least one live slot still has weights that sum to 1;
  * a token with no live slot produces no work at all;
  * live expert ids are mapped to the layer's compact slot numbering (0..kept-1), which is
    what the dispatch kernels index with.

Each layer has its own PrunedExpertIndex, so expert counts can differ from layer to layer.

Deliverable: whisper_atlas/atlas/native/runtime/moe_pruned_skipper.py
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Mapping

import numpy as np

_GGUF = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "gguf"))
if _GGUF not in sys.path:
    sys.path.insert(0, _GGUF)

from pruned_moe_loader import FORMAT_TAG, PrunedExpertIndex, load_index  # noqa: E402

DEAD = -1


@dataclass(frozen=True)
class SkipPlan:
    layer: int
    tokens: np.ndarray        # [L] token index of each live slot, in work-list order
    compact_ids: np.ndarray   # [L] layer-local compact expert slot for each live slot
    original_ids: np.ndarray  # [L] original expert id for each live slot
    weights: np.ndarray       # [L] renormalised router weight for each live slot
    live_slots: int
    dead_slots: int

    @property
    def kept_ratio(self) -> float:
        total = self.live_slots + self.dead_slots
        return self.live_slots / total if total else 1.0


class DeadSlotSkipper:
    def __init__(self, indices: Mapping[int, PrunedExpertIndex]):
        if not indices:
            raise ValueError("at least one layer index is required")
        self._indices = dict(indices)

    @classmethod
    def from_files(cls, paths: Mapping[int, str]) -> "DeadSlotSkipper":
        return cls({layer: load_index(p) for layer, p in paths.items()})

    @property
    def layers(self) -> list[int]:
        return sorted(self._indices)

    def expert_count(self, layer: int) -> int:
        return self._index(layer).expert_count

    def kept_count(self, layer: int) -> int:
        return len(self._index(layer).kept(layer))

    def _index(self, layer: int) -> PrunedExpertIndex:
        if layer not in self._indices:
            raise KeyError(f"no expert index for layer {layer}")
        return self._indices[layer]

    def plan(self, layer: int, idx: np.ndarray, weights: np.ndarray) -> SkipPlan:
        """Build the live-only work list for one layer.

        idx:     [tokens, K] router output, original expert ids, DEAD (-1) for empty slots
        weights: [tokens, K] router weights aligned with idx
        """
        index = self._index(layer)
        idx = np.asarray(idx, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float32)
        if idx.ndim != 2 or idx.shape != weights.shape:
            raise ValueError("idx and weights must share a [tokens, K] shape")
        remap = index.remap(layer)
        n_tok, k = idx.shape
        in_range = (idx >= 0) & (idx < index.expert_count)
        safe = np.where(in_range, idx, 0)
        live = in_range & (remap[safe] >= 0)

        w = np.where(live, weights, 0.0).astype(np.float32)
        totals = w.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.where(totals > 0, w / np.where(totals > 0, totals, 1.0), 0.0).astype(np.float32)

        tok_grid, slot_grid = np.nonzero(live)
        orig = idx[tok_grid, slot_grid]
        return SkipPlan(
            layer=layer,
            tokens=tok_grid.astype(np.int64),
            compact_ids=remap[orig].astype(np.int64),
            original_ids=orig.astype(np.int64),
            weights=norm[tok_grid, slot_grid].astype(np.float32),
            live_slots=int(live.sum()),
            dead_slots=int(n_tok * k - live.sum()),
        )


def main() -> int:
    """Self-check: layer 0 keeps {0,2,5,7} of 8; layer 1 keeps {1,2,3,4,6,7} of 8."""
    idx0 = {"format": FORMAT_TAG, "expert_count": 8, "expert_used_count": 2,
            "layers": {"0": [0, 2, 5, 7]}}
    idx1 = {"format": FORMAT_TAG, "expert_count": 8, "expert_used_count": 2,
            "layers": {"1": [1, 2, 3, 4, 6, 7]}}
    skipper = DeadSlotSkipper({0: load_index(idx0), 1: load_index(idx1)})
    idx = np.array([[1, 2], [0, 5]], dtype=np.int64)  # token 0 hits pruned expert 1 in layer 0
    w = np.array([[0.6, 0.4], [0.5, 0.5]], dtype=np.float32)
    plan = skipper.plan(0, idx, w)
    assert plan.dead_slots == 1 and plan.live_slots == 3
    assert np.allclose(np.bincount(plan.tokens, weights=plan.weights, minlength=2), [1.0, 1.0], atol=1e-6)
    print("MOE_PRUNED_SKIPPER_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
