"""Stable causal FP32 softmax with Gemma tanh logit soft-capping."""
from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from atlas.silicon.wgpu.kernels.rmsnorm_wgsl import RMSNORM_WGSL
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

_FP32_MAX = float(np.finfo(np.float32).max)
_REDUCTION = RMSNORM_WGSL[RMSNORM_WGSL.index("var<workgroup>"):RMSNORM_WGSL.index("@compute")]
SOFTMAX_WGSL = """
struct Params {
    width: u32, queries: u32, causal: u32, offset: u32,
    scale: f32, cap: f32, pad0: u32, pad1: u32
};
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

fn logit(index: u32) -> f32 {
    let raw = logits[index];
    if (raw == bitcast<f32>(0xff800000u)) { return raw; }
    let scaled = raw * params.scale;
    if (params.cap > 0.0) { return params.cap * tanh(scaled / params.cap); }
    return scaled;
}
""" + _REDUCTION + """
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let row = group.x;
    let lane = local.x;
    let base = row * params.width;
    let negative_infinity = bitcast<f32>(0xff800000u);
    var valid = params.width;
    if (params.causal == 1u) {
        valid = min(params.width, params.offset + (row % params.queries) + 1u);
    }
    var largest = negative_infinity;
    for (var col = lane; col < valid; col += 64u) { largest = max(largest, logit(base + col)); }
    let maximum = reduce(largest, lane, true);
    var sum = 0.0;
    if (maximum != negative_infinity) {
        for (var col = lane; col < valid; col += 64u) { sum += exp(logit(base + col) - maximum); }
    }
    let total = reduce(sum, lane, false);
    for (var col = lane; col < params.width; col += 64u) {
        var probability = 0.0;
        if (total > 0.0 && col < valid) { probability = exp(logit(base + col) - maximum) / total; }
        out[base + col] = probability;
    }
}
"""


def softmax(
    logits: Any, *, causal: bool = False, causal_offset: int = 0, scale: float = 1.0,
    softcap: float | None = None, driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    """Last-axis softmax; causal positions reset per penultimate axis; all-masked rows yield zero."""
    x = np.asarray(logits, dtype=np.float32)
    if x.ndim < 1 or not x.size or (causal and x.ndim < 2):
        raise ValueError("provide nonempty logits; causal softmax requires rank >= 2")
    if np.isnan(x).any() or np.isposinf(x).any():
        raise ValueError("logits cannot contain NaN or positive infinity")
    if not isinstance(causal, bool):
        raise ValueError("causal must be boolean")
    if (isinstance(causal_offset, bool) or not isinstance(causal_offset, int)
            or causal_offset < 0 or causal_offset > x.shape[-1] or (causal_offset and not causal)):
        raise ValueError("causal_offset must be within the key dimension and requires causal=True")
    if (isinstance(scale, bool) or not isinstance(scale, Real) or not math.isfinite(scale)
            or scale < 0 or scale > _FP32_MAX):
        raise ValueError("scale must be finite nonnegative FP32")
    if softcap is not None and (
        isinstance(softcap, bool) or not isinstance(softcap, Real) or not math.isfinite(softcap)
        or softcap < float(np.finfo(np.float32).tiny) or softcap > _FP32_MAX
    ):
        raise ValueError("softcap must be positive normal finite FP32")
    finite = x[np.isfinite(x)]
    if softcap is None and finite.size and float(np.max(np.abs(finite))) * scale > _FP32_MAX:
        raise ValueError("scaled logits would overflow FP32; lower scale or enable softcap")
    driver = driver if driver is not None else get_wgpu_driver()
    rows = x.size // x.shape[-1]
    if (rows > driver.device.limits["max-compute-workgroups-per-dimension"]
            or x.nbytes > driver.device.limits["max-storage-buffer-binding-size"]):
        raise ValueError("softmax inputs exceed selected device limits")
    queries = x.shape[-2] if x.ndim >= 2 else 1
    params = np.array([(x.shape[-1], queries, int(causal), causal_offset, scale, softcap or 0, 0, 0)],
                      dtype=[("width", "<u4"), ("queries", "<u4"), ("causal", "<u4"), ("offset", "<u4"),
                             ("scale", "<f4"), ("cap", "<f4"), ("pad0", "<u4"), ("pad1", "<u4")])
    pipeline = driver.compile_compute(SOFTMAX_WGSL)
    buffers = []
    try:
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(x)))
        buffers.append(driver.create_empty_storage_buffer(x.nbytes))
        buffers.append(driver.create_uniform_buffer(params))
        driver.dispatch(pipeline, buffers, (rows, 1, 1))
        return driver.read_buffer(buffers[1], np.float32, x.shape)
    finally:
        for buffer in buffers:
            buffer.destroy()


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_180_softmax.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_180_SOFTMAX_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
