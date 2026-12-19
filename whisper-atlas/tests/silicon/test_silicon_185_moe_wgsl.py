"""SILICON-185 acceptance: WGSL top-k MoE router + hybrid expert dispatcher."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.moe_wgsl import (  # noqa: E402
    MoeError, cpu_route, dispatch_experts,
)

_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from atlas.silicon.wgpu.moe_wgsl import GpuMoeRouter
from atlas.silicon.wgpu_driver import WgpuComputeDriver

adapter_index = int(sys.argv[3])
drv = WgpuComputeDriver(adapter_index=adapter_index)
rng = np.random.default_rng(185)
hidden = (rng.standard_normal((6, 16)) * 0.7).astype(np.float32)
router_w = rng.standard_normal((8, 16)).astype(np.float32)
router = GpuMoeRouter(drv)
ids, weights = router.route(hidden, router_w, top_k=2, temperature=0.8)
print("@@JSON@@" + json.dumps({
    "device": drv.info.device, "backend": drv.info.backend_type,
    "ids": ids.astype(int).tolist(), "weights": weights.astype(float).tolist(),
}))
"""


def _inputs():
    rng = np.random.default_rng(185)
    hidden = (rng.standard_normal((6, 16)) * 0.7).astype(np.float32)
    router_w = rng.standard_normal((8, 16)).astype(np.float32)
    return hidden, router_w


def _run_device(adapter_index: int) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, "x", str(ROOT), str(adapter_index)],
        capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr[-1500:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("@@JSON@@"))
    return json.loads(line[len("@@JSON@@"):])


def _vulkan_adapters():
    from atlas.silicon.wgpu_driver import WgpuComputeDriver
    picked = {}
    for info in WgpuComputeDriver.list_adapters():
        if info.backend_type.lower() == "vulkan":
            picked.setdefault(info.device, info.index)
    return picked


def test_cpu_route_semantics():
    hidden, router_w = _inputs()
    ids, weights = cpu_route(hidden, router_w, top_k=2, temperature=0.8)
    assert ids.shape == (6, 2) and weights.shape == (6, 2)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    # Top-2 of the softmax at temperature 0.8 must be the two largest logits.
    logits = hidden.astype(np.float64) @ router_w.astype(np.float64).T
    expected = np.argsort(-logits, axis=1)[:, :2]
    assert np.array_equal(ids, expected)


def test_dispatch_experts_matches_golden():
    rng = np.random.default_rng(5)
    hidden = rng.standard_normal((5, 8)).astype(np.float32)
    experts = [((rng.standard_normal((8, 16)) * 0.3).astype(np.float32),
                (rng.standard_normal((16, 8)) * 0.3).astype(np.float32))
               for _ in range(3)]
    router_w = rng.standard_normal((3, 8)).astype(np.float32)
    ids, weights = cpu_route(hidden, router_w, top_k=2, temperature=1.0)
    out, stats = dispatch_experts(hidden, ids, weights, experts)

    def silu(x):
        return x / (1.0 + np.exp(-x))

    golden = np.zeros_like(hidden, dtype=np.float64)
    for r in range(5):
        for slot in range(2):
            w1, w2 = (a.astype(np.float64) for a in experts[int(ids[r, slot])])
            golden[r] += weights[r, slot] * (silu(hidden[r].astype(np.float64) @ w1) @ w2)
    assert float(np.max(np.abs(out - golden.astype(np.float32)))) < 1e-5
    assert sum(s["tokens"] for s in stats.values()) == 10  # 5 tokens x top-2
    assert all(s["calls"] == 1 for s in stats.values())


def test_validation_errors():
    hidden, router_w = _inputs()
    with pytest.raises(MoeError):
        cpu_route(hidden, router_w, top_k=0)
    with pytest.raises(MoeError):
        cpu_route(hidden, router_w, top_k=99)
    with pytest.raises(MoeError):
        cpu_route(hidden, router_w, temperature=0.0)
    with pytest.raises(MoeError):  # dim mismatch (16 vs 8)
        cpu_route(hidden, np.zeros((4, 8), np.float32), top_k=2)
    with pytest.raises(MoeError):
        dispatch_experts(hidden, np.array([[99]]), np.array([[1.0]], np.float32),
                         [(np.eye(16), np.eye(16))])


def test_gpu_router_matches_cpu_on_nvidia():
    picked = _vulkan_adapters()
    nvidia = [idx for name, idx in picked.items() if "nvidia" in name.lower()]
    if not nvidia:
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    hidden, router_w = _inputs()
    cpu_ids, cpu_weights = cpu_route(hidden, router_w, top_k=2, temperature=0.8)
    result = _run_device(nvidia[0])
    assert result["ids"] == cpu_ids.astype(int).tolist()
    diff = float(np.max(np.abs(np.array(result["weights"]) - cpu_weights)))
    print(f"[SILICON-185] router {result['device']} weights max_diff={diff:.2e}")
    assert diff < 1e-4


def test_gpu_router_intel_when_present():
    picked = _vulkan_adapters()
    intel = [idx for name, idx in picked.items() if "intel" in name.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    hidden, router_w = _inputs()
    cpu_ids, cpu_weights = cpu_route(hidden, router_w, top_k=2, temperature=0.8)
    result = _run_device(intel[0])
    assert result["ids"] == cpu_ids.astype(int).tolist()
    assert float(np.max(np.abs(np.array(result["weights"]) - cpu_weights))) < 1e-4


def test_temperature_flattens_weights():
    hidden, router_w = _inputs()
    _i1, sharp = cpu_route(hidden, router_w, top_k=2, temperature=0.1)
    _i2, flat = cpu_route(hidden, router_w, top_k=2, temperature=10.0)
    assert float(sharp.max()) > float(flat.max())


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-185 PASS: WGSL top-k router matches CPU; hybrid dispatch golden-matched")
    raise SystemExit(rc)
