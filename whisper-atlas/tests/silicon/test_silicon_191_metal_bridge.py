"""SILICON-191 acceptance: .metal kernels compile + execute via the universal bridge."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.metal_bridge import (  # noqa: E402
    MetalBridge, MetalBridgeError, bridge_info, native_available,
    transpile_metal_to_wgsl, validate_metal_source,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

# Reuse the validated MSL kernels from SILICON-198 (single source of truth).
_spec = importlib.util.spec_from_file_location(
    "silicon198", Path(__file__).with_name("test_silicon_198_metal_validation.py"))
_s198 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _s198
_spec.loader.exec_module(_s198)


def test_native_detection_honest_on_this_host():
    info = bridge_info()
    if sys.platform.startswith("win"):
        assert info["native_metal"] is False  # Metal exists only on Apple OSes
        assert "WGSL" in info["execution"]
    assert info["platform"]


def test_transpile_rmsnorm_structure():
    program = transpile_metal_to_wgsl(_s198.METAL_RMSNORM)
    wgsl = program.wgsl
    assert program.entry == "rmsnorm_f32"
    assert "@group(0) @binding(0) var<storage, read> x:" in wgsl
    assert "@group(0) @binding(2) var<storage, read_write> y:" in wgsl
    assert "@group(0) @binding(3) var<uniform> params: Params;" in wgsl
    assert "struct Params" in wgsl and "rows: u32," in wgsl
    assert "var<workgroup> shared_sum: array<f32, 64>;" in wgsl
    assert "workgroupBarrier()" in wgsl
    assert "inverseSqrt(" in wgsl
    assert "wg_id.x" in wgsl and "lid.x" in wgsl
    assert "threadgroup" not in wgsl and "[[buffer" not in wgsl
    kinds = {p.binding: p.kind for p in program.params if p.binding is not None}
    assert kinds == {0: "buffer_read", 1: "buffer_read",
                     2: "buffer_write", 3: "uniform"}


def test_transpile_matvec_scalar_uniform():
    program = transpile_metal_to_wgsl(_s198.METAL_MATVEC)
    assert "struct Uniform3" in program.wgsl
    assert "var<uniform> u3: Uniform3;" in program.wgsl
    assert "u3.value" in program.wgsl  # bare `cols` rewritten
    assert "var<workgroup> partial: array<f32, 64>;" in program.wgsl


def test_validation_rejects_wgsl_and_garbage():
    assert validate_metal_source(_s198.METAL_RMSNORM) == []
    assert validate_metal_source("@compute fn main() {}") != []
    bridge = MetalBridge()
    with pytest.raises(MetalBridgeError):
        bridge.compile("fn not_metal() { return; }")
    with pytest.raises(MetalBridgeError):
        bridge.compile(_s198.METAL_RMSNORM, entry="missing_entry")


def test_execute_metal_rmsnorm_on_nvidia_vulkan():
    adapters = WgpuComputeDriver.list_adapters()
    if not any("nvidia" in a.device.lower() for a in adapters):
        pytest.skip("no NVIDIA adapter on this host")
    rng = np.random.default_rng(191)
    rows, cols, eps = 8, 512, 1e-6
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    w = rng.standard_normal((cols,)).astype(np.float32)
    golden = ((x.astype(np.float64)
               / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps))
              * w.astype(np.float64)).astype(np.float32)
    params = np.zeros(1, dtype=[("rows", "<u4"), ("cols", "<u4"),
                                ("eps", "<f4"), ("pad", "<u4")])
    params["rows"], params["cols"], params["eps"] = rows, cols, eps

    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    bridge = MetalBridge(drv)
    outputs = bridge.execute(
        _s198.METAL_RMSNORM,
        buffers={0: x, 1: w, 2: np.zeros_like(x), 3: params},
        workgroups=(rows, 1, 1),
        entry="rmsnorm_f32",
    )
    assert set(outputs) == {2}
    diff = float(np.max(np.abs(outputs[2] - golden)))
    print(f"[SILICON-191] metal->wgsl rmsnorm on {drv.info.device}: max_diff={diff:.2e}")
    assert diff < 1e-5


def test_execute_metal_matvec_on_nvidia_vulkan():
    adapters = WgpuComputeDriver.list_adapters()
    if not any("nvidia" in a.device.lower() for a in adapters):
        pytest.skip("no NVIDIA adapter on this host")
    rng = np.random.default_rng(7)
    rows, cols = 4, 64
    a = rng.standard_normal((rows, cols)).astype(np.float32)
    x = rng.standard_normal((cols,)).astype(np.float32)
    golden = (a.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
    cols_buf = np.array([cols], dtype="<u4")

    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    bridge = MetalBridge(drv)
    outputs = bridge.execute(
        _s198.METAL_MATVEC,
        buffers={0: a, 1: x, 2: np.zeros(rows, dtype=np.float32), 3: cols_buf},
        workgroups=(rows, 1, 1),
        entry="matvec_f32",
    )
    diff = float(np.max(np.abs(outputs[2] - golden)))
    print(f"[SILICON-191] metal->wgsl matvec on {drv.info.device}: max_diff={diff:.2e}")
    assert diff < 1e-4


def test_execute_missing_buffer_is_typed_error():
    bridge = MetalBridge()
    with pytest.raises(MetalBridgeError, match="missing buffer"):
        bridge.execute(_s198.METAL_RMSNORM, buffers={0: np.zeros(4, np.float32)},
                       workgroups=(1, 1, 1), entry="rmsnorm_f32",
                       driver=get_wgpu_driver(prefer_vendor="NVIDIA",
                                              prefer_backend="Vulkan"))


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-191 PASS: .metal kernels compile via bridge and execute on Vulkan")
    raise SystemExit(rc)
