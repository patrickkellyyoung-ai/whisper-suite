"""HTTP views of real MoE GPU observations and non-destructive pruning plans."""
from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.silicon.moe_pruner import ExpertActivityProfiler

PROFILE_PATH = "/v1/atlas/moe/profile"
LOGGER = logging.getLogger(__name__)


class MoeProfileController:
    """Bind profilers actually fed by model dispatch to runtime.silicon_moe_profile.

    The plan action exposes explicit kept/removed IDs and remapping. It does not
    mutate a live model or claim quality preservation. Model owners apply the
    same plan to all expert tensors/router rows after their calibration review.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._profilers: dict[int, ExpertActivityProfiler] = {}

    def register(self, layer: int, profiler: ExpertActivityProfiler) -> None:
        if type(layer) is not int or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        if not isinstance(profiler, ExpertActivityProfiler):
            raise TypeError("profiler must be an ExpertActivityProfiler")
        with self._lock:
            self._profilers[layer] = profiler

    @staticmethod
    def _snapshot(layer: int, profiler: ExpertActivityProfiler) -> dict[str, Any]:
        state = profiler.snapshot()
        return {"layer": layer, "device": str(profiler.device), "experts": profiler.experts,
                "observed_tokens": state.observed_tokens, "counts": list(state.counts),
                "weight_sums": list(state.weight_sums),
                "count_unit": "dispatch slots, including repeated IDs"}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            profilers = sorted(self._profilers.items())
        return {"object": "atlas.moe.profile",
                "layers": [self._snapshot(layer, profiler) for layer, profiler in profilers]}

    def action(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict) or type(body.get("layer")) is not int or body["layer"] < 0:
            raise ValueError("provide a nonnegative integer layer")
        layer, action = body["layer"], body.get("action")
        if action not in ("plan", "reset"):
            raise ValueError("action must be 'plan' or 'reset'")
        allowed = {"layer", "action"}
        if action == "plan":
            allowed |= {"min_count", "min_fraction", "min_tokens", "protected"}
        if set(body) - allowed:
            raise ValueError("unknown fields for the requested action")
        protected = body.get("protected", [])
        if not isinstance(protected, list):
            raise ValueError("protected must be a list of expert IDs")
        with self._lock:
            if layer not in self._profilers:
                raise KeyError(f"no registered profiler for layer {layer}")
            profiler = self._profilers[layer]
        if action == "reset":
            profiler.reset()
            return {"object": "atlas.moe.profile.layer", **self._snapshot(layer, profiler)}
        plan = profiler.plan(min_count=body.get("min_count", 1), min_fraction=body.get("min_fraction", 0.),
                             min_tokens=body.get("min_tokens", 1), protected=tuple(protected))
        return {"object": "atlas.moe.pruning_plan", "layer": layer, "applied": False,
                "kept": list(plan.kept), "removed": list(plan.removed), "old_to_new": list(plan.old_to_new),
                "warning": "observed-activity plan only; no model mutation or quality guarantee"}


def handle_moe_profile_route(method: str, path: str, body: Any,
                             controller: MoeProfileController | None) -> tuple[int, dict[str, Any]] | None:
    if path != PROFILE_PATH:
        return None
    if controller is None:
        return 503, {"error": {"code": "moe_profile_unavailable",
                               "message": "no model activity profilers are bound to this runtime"}}
    try:
        if method == "GET":
            return 200, controller.snapshot()
        if method == "POST":
            return 200, controller.action(body)
    except ValueError as error:
        return 400, {"error": {"code": "invalid_moe_profile", "message": str(error)}}
    except KeyError as error:
        return 404, {"error": {"code": "moe_layer_not_found", "message": str(error)}}
    except RuntimeError as error:
        LOGGER.exception("MoE GPU activity request failed")
        return 503, {"error": {"code": "moe_profile_failed", "message": str(error)}}
    return 405, {"error": {"code": "method_not_allowed", "message": "use GET or POST"}}


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_120_api_moe_profile.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_120_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
