"""SILICON-192: exercise real routed compute on the available hardware."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.universal_router import (  # noqa: E402
    BackendRouter,
    BackendUnavailable,
    CpuBackend,
    discover_backends,
)

PASS_TOKEN = "SILICON_192_UNIVERSAL_ROUTER_PASS"


def test_cpu_backend_executes_and_validates_vector_add() -> None:
    cpu = CpuBackend()
    result = cpu.vector_add([1.25, -2.0, 8.5], [2.75, 5.0, -0.5])
    np.testing.assert_allclose(result, np.array([4.0, 3.0, 8.0], dtype=np.float32))
    with pytest.raises(ValueError, match="lengths differ"):
        cpu.vector_add([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        cpu.vector_add([[1.0]], [[2.0]])


def test_router_falls_back_to_cpu_and_can_require_requested_provider() -> None:
    fallback = BackendRouter("hip", allow_fallback=True, backends=[CpuBackend()])
    assert fallback.info.name == "cpu"
    np.testing.assert_array_equal(fallback.vector_add([2, 4], [3, 5]), [5, 9])
    with pytest.raises(BackendUnavailable, match="requested hip backend unavailable"):
        BackendRouter("hip", allow_fallback=False, backends=[CpuBackend()])


def test_auto_router_executes_on_every_discovered_live_gpu_backend() -> None:
    discovery = discover_backends()
    gpu_backends = [backend for backend in discovery.backends if backend.info.name != "cpu"]
    assert gpu_backends, "SILICON-192 requires at least one live CUDA/HIP/Metal/wgpu device"

    left = np.array([0.25, -1.5, 4.0, 9.25, 0.0], dtype=np.float32)
    right = np.array([1.75, 2.5, -3.0, 0.75, -8.0], dtype=np.float32)
    expected = np.array([2.0, 1.0, 1.0, 10.0, -8.0], dtype=np.float32)
    exercised = []
    for backend in gpu_backends:
        actual = backend.vector_add(left, right)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
        exercised.append(f"{backend.info.name}:{backend.info.api}:{backend.info.device}")

    router = BackendRouter()
    np.testing.assert_allclose(router.vector_add(left, right), expected, rtol=0, atol=1e-6)
    assert router.info.name == gpu_backends[0].info.name
    print("live GPU compute: " + ", ".join(exercised))


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
