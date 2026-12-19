"""Native ATLAS v3 selection and numerical verification for swarm_core."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOKEN = "ATLAS3-173-R2_OK"


def _run_probe(engine: Any, backend: str) -> dict[str, float | bool]:
    import numpy as np
    import torch

    a_np = np.array([0.25, -1.5, 3.0, 8.0], dtype=np.float32)
    b_np = np.array([2.0, 0.5, -4.0, 1.25], dtype=np.float32)
    x_np = np.array([[1.0, -2.0, 3.0, -4.0], [0.5, 0.25, -0.75, 2.0]], dtype=np.float32)
    w_np = np.array([1.0, 0.5, 2.0, -1.0], dtype=np.float32)
    if backend == "cuda":
        device = torch.device("cuda:0")
        actual_add = engine.elementwise_add(torch.as_tensor(a_np, device=device),
                                            torch.as_tensor(b_np, device=device)).detach().cpu().numpy()
        actual_norm = engine.rmsnorm(torch.as_tensor(x_np, device=device),
                                     torch.as_tensor(w_np, device=device)).detach().cpu().numpy()
    elif backend == "wgpu":
        actual_add = np.asarray(engine.elementwise_add(a_np, b_np), dtype=np.float32)
        actual_norm = np.asarray(engine.rmsnorm(x_np, w_np), dtype=np.float32)
    else:
        actual_add = np.asarray(engine.elementwise_add(torch.as_tensor(a_np),
                                                       torch.as_tensor(b_np)).detach().cpu(), dtype=np.float32)
        actual_norm = np.asarray(engine.rmsnorm(torch.as_tensor(x_np),
                                                torch.as_tensor(w_np)).detach().cpu(), dtype=np.float32)
    expected_add = a_np + b_np
    expected_norm = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6) * w_np
    add_error = float(np.max(np.abs(actual_add - expected_add)))
    norm_error = float(np.max(np.abs(actual_norm - expected_norm)))
    finite = bool(np.isfinite(actual_add).all() and np.isfinite(actual_norm).all())
    return {"add_max_abs_error": add_error, "rmsnorm_max_abs_error": norm_error,
            "finite": finite, "passed": finite and add_error <= 1e-4 and norm_error <= 1e-4}


def verify_native_backend(preferred: str | None = None, selector: Any = None,
                          tolerance: float = 1e-4) -> dict[str, Any]:
    """Select the pure-silicon engine and verify two operations against NumPy."""
    if not math.isfinite(tolerance) or tolerance <= 0 or tolerance > 0.01:
        raise ValueError("tolerance must be within (0, 0.01]")
    if selector is None:
        from atlas.native.cutover.silicon_selector import SiliconDeviceSelector
        selector = SiliconDeviceSelector(verify=True)
    started = time.perf_counter()
    selection = selector.select(preferred=preferred, verify=True)
    if selection.backend not in {"cuda", "wgpu", "cpu"}:
        raise RuntimeError(f"selected backend has no verified core ops: {selection.backend}")
    probe = _run_probe(selection.engine, selection.backend)
    probe["passed"] = (probe["finite"] and probe["add_max_abs_error"] <= tolerance
                       and probe["rmsnorm_max_abs_error"] <= tolerance)
    report = {
        "ok": bool(probe["passed"]), "backend": selection.backend,
        "requested": selection.requested, "verification": probe,
        "tolerance": tolerance, "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        "evidence": list(selection.evidence),
        "backends": [score.to_dict() for score in selection.scores],
        "runtime": "atlas-pure-silicon",
    }
    if not report["ok"]:
        raise RuntimeError(f"native ATLAS numerical verification failed: {probe}")
    return report


def main() -> int:
    report = verify_native_backend()
    print(json.dumps(report, indent=2, sort_keys=True))
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
