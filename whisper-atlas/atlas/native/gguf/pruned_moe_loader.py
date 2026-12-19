"""GGUF pruned-MoE sparse expert index loader.

A pruned Mixture-of-Experts model keeps only a subset of each layer's experts. The
pruner writes a JSON sidecar next to the GGUF file:

    {
      "format": "whisper-atlas-moe-prune/1",
      "expert_count": 8,                 # experts in the unpruned model
      "expert_used_count": 2,            # top-k the router selects per token
      "layers": {
        "0": [0, 2, 5, 7],               # original expert ids kept in layer 0
        "1": [1, 2, 3, 4, 6, 7]
      }
    }

This module validates that index, builds a per-layer remap from original expert id
to compact slot (-1 when pruned), and routes tokens: router logits for pruned experts
are masked out, the top-k is taken over the kept experts only, and the selected
weights are renormalised with a softmax. Results are returned in original expert
ids so downstream code and the GGUF tensors keep their original numbering.

Deliverable: whisper_atlas/atlas/native/gguf/pruned_moe_loader.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Mapping

import numpy as np

FORMAT_TAG = "whisper-atlas-moe-prune/1"


class PruneIndexError(ValueError):
    """The pruned-expert sidecar is malformed or inconsistent."""


@dataclass(frozen=True)
class LayerExperts:
    kept: tuple[int, ...]  # sorted original expert ids
    remap: np.ndarray  # shape (expert_count,), compact slot or -1


class PrunedExpertIndex:
    def __init__(self, expert_count: int, expert_used_count: int, layers: Mapping[int, tuple[int, ...]]):
        self.expert_count = expert_count
        self.expert_used_count = expert_used_count
        self._layers: dict[int, LayerExperts] = {}
        for layer, kept in layers.items():
            self._layers[layer] = self._build_layer(layer, kept)

    def _build_layer(self, layer: int, kept) -> LayerExperts:
        ids = [int(x) for x in kept]
        if len(set(ids)) != len(ids):
            raise PruneIndexError(f"layer {layer}: duplicate expert ids")
        if ids != sorted(ids):
            raise PruneIndexError(f"layer {layer}: expert ids must be sorted")
        for e in ids:
            if not 0 <= e < self.expert_count:
                raise PruneIndexError(f"layer {layer}: expert id {e} outside 0..{self.expert_count - 1}")
        if len(ids) < self.expert_used_count:
            raise PruneIndexError(
                f"layer {layer}: keeps {len(ids)} experts but the router needs {self.expert_used_count}"
            )
        remap = np.full(self.expert_count, -1, dtype=np.int32)
        for slot, e in enumerate(ids):
            remap[e] = slot
        return LayerExperts(tuple(ids), remap)

    @property
    def layers(self) -> list[int]:
        return sorted(self._layers)

    def kept(self, layer: int) -> tuple[int, ...]:
        return self._layer(layer).kept

    def remap(self, layer: int) -> np.ndarray:
        return self._layer(layer).remap.copy()

    def _layer(self, layer: int) -> LayerExperts:
        if layer not in self._layers:
            raise PruneIndexError(f"no expert index for layer {layer}")
        return self._layers[layer]

    def route(self, layer: int, router_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Top-k routing restricted to kept experts.

        router_logits: (tokens, expert_count). Returns (expert_ids, weights), both
        (tokens, expert_used_count), with expert_ids in original numbering and
        weights summing to 1 per token.
        """
        info = self._layer(layer)
        logits = np.asarray(router_logits, dtype=np.float32)
        if logits.ndim != 2 or logits.shape[1] != self.expert_count:
            raise ValueError(f"router_logits must be (tokens, {self.expert_count})")
        kept = np.array(info.kept, dtype=np.int64)
        kept_logits = logits[:, kept]  # pruned experts never enter the candidate set
        k = self.expert_used_count
        order = np.argsort(-kept_logits, axis=1, kind="stable")[:, :k]
        chosen_slots = np.take_along_axis(np.broadcast_to(kept, kept_logits.shape), order, axis=1)
        chosen_logits = np.take_along_axis(kept_logits, order, axis=1)
        shifted = chosen_logits - chosen_logits.max(axis=1, keepdims=True)
        weights = np.exp(shifted)
        weights = weights / weights.sum(axis=1, keepdims=True)
        return chosen_slots.astype(np.int64), weights.astype(np.float32)


def load_index(source) -> PrunedExpertIndex:
    """Load from a JSON file path or an already-parsed dict, validating the format tag."""
    if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__"):
        with open(source, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    elif isinstance(source, Mapping):
        data = dict(source)
    else:
        raise PruneIndexError("source must be a path or a mapping")
    if data.get("format") != FORMAT_TAG:
        raise PruneIndexError(f"unsupported format tag: {data.get('format')!r}")
    try:
        expert_count = int(data["expert_count"])
        used = int(data["expert_used_count"])
        raw_layers = data["layers"]
    except (KeyError, TypeError, ValueError) as exc:
        raise PruneIndexError(f"missing or invalid field: {exc}") from exc
    if expert_count <= 0 or used <= 0 or used > expert_count:
        raise PruneIndexError("expert_count and expert_used_count must satisfy 0 < used <= count")
    layers = {}
    for key, kept in raw_layers.items():
        try:
            layers[int(key)] = tuple(int(x) for x in kept)
        except (TypeError, ValueError) as exc:
            raise PruneIndexError(f"layer {key}: invalid expert list") from exc
    return PrunedExpertIndex(expert_count, used, layers)


def main() -> int:
    """Self-check: a 6-expert layer pruned to {1, 3, 4, 5}, routing top-2."""
    idx = load_index({
        "format": FORMAT_TAG,
        "expert_count": 6,
        "expert_used_count": 2,
        "layers": {"0": [1, 3, 4, 5]},
    })
    logits = np.array([[9.0, 0.0, 0.0, 2.0, 1.0, 0.5]], dtype=np.float32)
    ids, w = idx.route(0, logits)
    # Kept logits: e1=0.0, e3=2.0, e4=1.0, e5=0.5 -> top-2 are e3 then e4.
    assert ids[0].tolist() == [3, 4], ids
    expected = np.exp([2.0, 1.0]) / np.exp([2.0, 1.0]).sum()
    assert np.allclose(w[0], expected, atol=1e-6), w
    print("PRUNED_MOE_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
