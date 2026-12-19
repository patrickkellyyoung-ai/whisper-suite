"""Live slider controls for explicitly registered model activation hooks.

Bind ``runtime.silicon_steering = controller`` after registering model directions
and attaching controller.steering hooks to the actual model blocks. The API never
pretends an unbound model is steerable and cannot upload arbitrary vectors.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from atlas.silicon.steering import ActivationSteering, _strength

STEERING_PATH = "/v1/atlas/steering"


class SteeringController:
    def __init__(self, steering: ActivationSteering | None = None):
        self.steering = steering if steering is not None else ActivationSteering()
        self._lock = threading.RLock()
        self._layers: dict[int, dict[str, Any]] = {}

    def register(self, layer: int, vector: torch.Tensor, *, strength: float = 0.,
                 enabled: bool = True) -> None:
        strength = _strength(strength)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be bool")
        if not isinstance(vector, torch.Tensor) or not torch.isfinite(vector).all().item():
            raise ValueError("steering direction must be a finite tensor")
        with self._lock:
            self.steering.set_direction(layer, vector, strength=strength if enabled else 0.)
            self._layers[layer] = {"layer": layer, "strength": strength, "enabled": enabled,
                                   "hidden_size": vector.numel(), "device": str(vector.device)}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"object": "atlas.steering", "layers": [dict(self._layers[key]) for key in sorted(self._layers)],
                    "scope": "registered block hooks; vectors and model attachment are server-managed"}

    def update(self, body: dict[str, Any]) -> dict[str, Any]:
        if (not isinstance(body, dict) or set(body) - {"layer", "strength", "enabled"}
                or "layer" not in body or not ({"strength", "enabled"} & set(body))):
            raise ValueError("provide layer and strength and/or enabled, with no unknown fields")
        layer = body["layer"]
        if type(layer) is not int or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        strength = _strength(body["strength"]) if "strength" in body else None
        enabled = body.get("enabled")
        if "enabled" in body and not isinstance(enabled, bool):
            raise ValueError("enabled must be bool")
        with self._lock:
            if layer not in self._layers:
                raise KeyError(f"no registered direction for layer {layer}")
            state = dict(self._layers[layer])
            if strength is not None:
                state["strength"] = strength
            if enabled is not None:
                state["enabled"] = enabled
            effective = state["strength"] if state["enabled"] else 0.
            self.steering.set_strength(layer, effective)
            self._layers[layer] = state
            return dict(state)


def handle_steering_route(method: str, path: str, body: Any,
                          controller: SteeringController | None) -> tuple[int, dict[str, Any]] | None:
    if path != STEERING_PATH:
        return None
    if controller is None:
        return 503, {"error": {"code": "steering_unavailable",
                               "message": "no model steering controller is bound to this runtime"}}
    if method == "GET":
        return 200, controller.snapshot()
    if method != "POST":
        return 405, {"error": {"code": "method_not_allowed", "message": "use GET or POST"}}
    try:
        state = controller.update(body)
    except ValueError as error:
        return 400, {"error": {"code": "invalid_steering", "message": str(error)}}
    except KeyError as error:
        return 404, {"error": {"code": "steering_layer_not_found", "message": str(error)}}
    return 200, {"object": "atlas.steering.layer", **state}


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_118_api_steering.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_118_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
