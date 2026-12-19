"""Fused stable FP32 RMSNorm and per-head Q/K normalization in WGSL."""
from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

RMSNORM_WGSL = """
struct Params { width: u32, rows: u32, epsilon: f32, offset: f32 };
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
var<workgroup> scratch: array<f32, 64>;

fn reduce(value: f32, lane: u32, maximum: bool) -> f32 {
    scratch[lane] = value;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            if (maximum) { scratch[lane] = max(scratch[lane], scratch[lane + stride]); }
            else { scratch[lane] += scratch[lane + stride]; }
        }
        workgroupBarrier();
        stride /= 2u;
    }
    let result = scratch[0];
    workgroupBarrier();
    return result;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let row = group.x;
    let lane = local.x;
    let base = row * params.width;
    var largest = 0.0;
    for (var col = lane; col < params.width; col += 64u) {
        largest = max(largest, abs(input[base + col]));
    }
    let scale = max(reduce(largest, lane, true), sqrt(params.epsilon));
    var squares = 0.0;
    for (var col = lane; col < params.width; col += 64u) {
        let scaled = input[base + col] / scale;
        squares += scaled * scaled;
    }
    let mean = reduce(squares, lane, false) / f32(params.width);
    let inverse = inverseSqrt(mean + (params.epsilon / scale) / scale);
    for (var col = lane; col < params.width; col += 64u) {
        out[base + col] = (input[base + col] / scale) * inverse * (weight[col] + params.offset);
    }
}
"""


def _prepare_norm(
    values: Any, weight: Any, *, eps: float = 1e-6, gemma: bool = False,
    driver: WgpuComputeDriver | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, WgpuComputeDriver]:
    x = np.asarray(values, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    if x.ndim < 1 or not x.size or w.shape != (x.shape[-1],):
        raise ValueError("weight must match the nonempty input last dimension")
    if not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("RMSNorm inputs must contain finite FP32 values")
    if (isinstance(eps, bool) or not isinstance(eps, Real) or not math.isfinite(eps)
            or eps < np.finfo(np.float32).tiny or eps > np.finfo(np.float32).max):
        raise ValueError("eps must be positive normal finite FP32")
    if not isinstance(gemma, bool):
        raise ValueError("gemma must be boolean")
    driver = driver if driver is not None else get_wgpu_driver()
    width = x.shape[-1]
    rows = x.size // width
    if (rows > driver.device.limits["max-compute-workgroups-per-dimension"]
            or x.nbytes > driver.device.limits["max-storage-buffer-binding-size"]):
        raise ValueError("RMSNorm input exceeds selected device limits")
    params = np.array([(width, rows, eps, float(gemma))],
                      dtype=[("width", "<u4"), ("rows", "<u4"), ("epsilon", "<f4"), ("offset", "<f4")])
    return x, w, params, driver


def rms_norm(
    values: Any, weight: Any, *, eps: float = 1e-6, gemma: bool = False,
    driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    """Normalize the last dimension; Gemma multiplies by weight + 1."""
    x, w, params, driver = _prepare_norm(values, weight, eps=eps, gemma=gemma, driver=driver)
    pipeline = driver.compile_compute(RMSNORM_WGSL)
    buffers = []
    try:
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(x)))
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(w)))
        buffers.append(driver.create_empty_storage_buffer(x.nbytes))
        buffers.append(driver.create_uniform_buffer(params))
        driver.dispatch(pipeline, buffers, (int(params["rows"][0]), 1, 1))
        return driver.read_buffer(buffers[2], np.float32, x.shape)
    finally:
        for buffer in buffers:
            buffer.destroy()


def qk_rms_norm(
    query: Any, key: Any, query_weight: Any, key_weight: Any, *,
    eps: float = 1e-6, gemma: bool = False, driver: WgpuComputeDriver | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent per-head RMSNorm; GQA may use different Q and K head counts."""
    q = np.asarray(query)
    k = np.asarray(key)
    if q.ndim < 2 or k.ndim < 2 or q.shape[-1] != k.shape[-1]:
        raise ValueError("Q and K must have rank >= 2 and matching head dimensions")
    driver = driver if driver is not None else get_wgpu_driver()
    return (rms_norm(q, query_weight, eps=eps, gemma=gemma, driver=driver),
            rms_norm(k, key_weight, eps=eps, gemma=gemma, driver=driver))


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_176_rmsnorm_wgsl.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_176_RMSNORM_WGSL_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
