"""Thread-safe, model-local counters from observed sparse MoE execution."""
from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.moe.config import MoEConfig


def _integer(name: str, value: int, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass
class _Layer:
    config: MoEConfig
    expert_parameters: tuple[int, ...]
    shared_parameters: int
    expert_hits: list[int] = field(default_factory=list)
    tokens: int = 0
    active_parameter_sum: int = 0
    cache_hits: int = 0
    cache_lookups: int = 0

    def reset(self) -> None:
        self.expert_hits = [0] * self.config.num_experts
        self.tokens = self.active_parameter_sum = self.cache_hits = self.cache_lookups = 0


class MoETelemetry:
    """Record routes after successful execution; never infer cache hits from routing.

    Parameter ratios are token-averaged active expert parameters divided by all
    expert parameters, including always-on shared experts in both. Router and
    attention parameters are outside this explicitly expert-only scope.
    """

    def __init__(self) -> None:
        self._layers: dict[int, _Layer] = {}
        self._lock = threading.RLock()

    def register_layer(
        self, layer_id: int, config: MoEConfig, expert_parameters: Sequence[int],
        *, shared_parameters: int = 0,
    ) -> None:
        _integer("layer_id", layer_id)
        if not isinstance(config, MoEConfig):
            raise TypeError("config must be a MoEConfig")
        parameters = tuple(_integer("expert_parameters", n, 1) for n in expert_parameters)
        if len(parameters) != config.num_experts:
            raise ValueError("expert parameter counts must match num_experts")
        _integer("shared_parameters", shared_parameters)
        if bool(config.shared_experts) != bool(shared_parameters):
            raise ValueError("shared parameter counts must match shared-expert presence")
        with self._lock:
            if layer_id in self._layers:
                raise ValueError(f"layer {layer_id} already registered")
            layer = _Layer(config, parameters, shared_parameters)
            layer.reset()
            self._layers[layer_id] = layer

    def record(
        self, layer_id: int, expert_ids: Sequence[Sequence[int]],
        *, cache_hits: Sequence[Sequence[bool]] | None = None,
    ) -> None:
        """Count each selected expert per token; optional flags are real cache lookups."""
        _integer("layer_id", layer_id)
        routes = [tuple(row) for row in expert_ids]
        flags = None if cache_hits is None else [tuple(row) for row in cache_hits]
        with self._lock:
            if layer_id not in self._layers:
                raise KeyError(f"unregistered MoE layer {layer_id}")
            layer = self._layers[layer_id]
            if flags is not None and len(flags) != len(routes):
                raise ValueError("cache flags must match token rows")
            for index, row in enumerate(routes):
                if len(row) != layer.config.top_k or len(set(row)) != len(row):
                    raise ValueError("each token must select top_k distinct experts")
                for expert in row:
                    _integer("expert_id", expert)
                    if expert >= layer.config.num_experts:
                        raise ValueError(f"expert {expert} is out of range")
                if flags is not None:
                    if len(flags[index]) != len(row) or any(type(hit) is not bool for hit in flags[index]):
                        raise ValueError("cache flags must be booleans matching selected experts")
            for row in routes:
                for expert in row:
                    layer.expert_hits[expert] += 1
                layer.active_parameter_sum += (
                    sum(layer.expert_parameters[expert] for expert in row) + layer.shared_parameters
                )
            layer.tokens += len(routes)
            if flags is not None:
                layer.cache_hits += sum(sum(row) for row in flags)
                layer.cache_lookups += sum(len(row) for row in flags)

    def snapshot(self) -> dict:
        with self._lock:
            layers = {}
            for layer_id, layer in self._layers.items():
                total = sum(layer.expert_parameters) + layer.shared_parameters
                layers[str(layer_id)] = {
                    "expert_hit_counts": list(layer.expert_hits),
                    "token_observations": layer.tokens,
                    "cache_hits": layer.cache_hits,
                    "cache_lookups": layer.cache_lookups,
                    "cache_hit_ratio": (
                        layer.cache_hits / layer.cache_lookups if layer.cache_lookups else None
                    ),
                    "total_expert_parameters": total,
                    "mean_active_expert_parameters": (
                        layer.active_parameter_sum / layer.tokens if layer.tokens else None
                    ),
                    "active_vs_total_parameter_ratio": (
                        layer.active_parameter_sum / (layer.tokens * total) if layer.tokens else None
                    ),
                }
            return {"layers": layers, "scope": "token-averaged expert parameters; includes shared experts"}

    def reset(self) -> None:
        with self._lock:
            for layer in self._layers.values():
                layer.reset()


def main() -> int:
    import unittest

    suite = unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parents[2] / "tests"), pattern="test_moe_telemetry.py",
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print("ATLAS-372 PASS: live sparse MoE counters, cache observations and parameter ratios verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
