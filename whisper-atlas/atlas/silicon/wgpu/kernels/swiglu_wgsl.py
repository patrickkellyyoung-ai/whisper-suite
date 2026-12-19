"""Fused FP32 SwiGLU and GeGLU on native cross-vendor WGSL compute."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

GATED_ACTIVATION_WGSL = """
struct Params { count: u32, mode: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn erf_approx(x: f32) -> f32 {
    let magnitude = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * magnitude);
    let polynomial = (((((1.061405429 * t - 1.453152027) * t)
                         + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return select(-1.0, 1.0, x >= 0.0) * (1.0 - polynomial * exp(-magnitude * magnitude));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.count) { return; }
    let value = gate[index];
    var activation: f32;
    if (params.mode == 0u) {
        if (value >= 0.0) {
            activation = value / (1.0 + exp(-value));
        } else {
            let e = exp(value);
            activation = value * e / (1.0 + e);
        }
    } else if (params.mode == 1u) {
        activation = 0.5 * value * (1.0 + erf_approx(value * 0.7071067811865475));
    } else {
        activation = 0.5 * value * (1.0 + tanh(
            0.7978845608028654 * (value + 0.044715 * value * value * value)));
    }
    out[index] = activation * up[index];
}
"""


def _gated(gate: Any, up: Any, mode: int, driver: WgpuComputeDriver | None) -> np.ndarray:
    left = np.asarray(gate, dtype=np.float32)
    right = np.asarray(up, dtype=np.float32)
    if left.shape != right.shape:
        raise ValueError("gate and up must have identical shapes")
    if not left.size:
        raise ValueError("gate and up must not be empty")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("gate and up must contain finite FP32 values")
    driver = driver if driver is not None else get_wgpu_driver()
    groups = (left.size + 255) // 256
    if (groups > driver.device.limits["max-compute-workgroups-per-dimension"]
            or left.nbytes > driver.device.limits["max-storage-buffer-binding-size"]):
        raise ValueError("activation inputs exceed the selected device limits")
    pipeline = driver.compile_compute(GATED_ACTIVATION_WGSL)
    buffers = []
    try:
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(left)))
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(right)))
        buffers.append(driver.create_empty_storage_buffer(left.nbytes))
        buffers.append(driver.create_uniform_buffer(np.array([left.size, mode, 0, 0], dtype=np.uint32)))
        driver.dispatch(pipeline, buffers, (groups, 1, 1))
        return driver.read_buffer(buffers[2], np.float32, left.shape)
    finally:
        for buffer in buffers:
            buffer.destroy()


def swiglu(gate: Any, up: Any, *, driver: WgpuComputeDriver | None = None) -> np.ndarray:
    """Compute stable SiLU(gate) * up with FP32 storage and intermediates."""
    return _gated(gate, up, 0, driver)


def geglu(
    gate: Any, up: Any, *, approximate: str = "none", driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    """GELU(gate) * up; 'none' uses an erf polynomial, 'tanh' uses tanh GELU."""
    if approximate not in ("none", "tanh"):
        raise ValueError("approximate must be 'none' or 'tanh'")
    return _gated(gate, up, 1 if approximate == "none" else 2, driver)


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_179_swiglu_wgsl.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_179_SWIGLU_WGSL_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
