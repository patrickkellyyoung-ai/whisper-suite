"""Packed GGML Q8_0 dequantization and fused matrix-vector multiply on WGSL."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from atlas.silicon.wgpu.kernels.softmax_wgsl import _REDUCTION
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

BLOCK_ELEMENTS = 32
BLOCK_BYTES = 34
_HEADER = """
struct Params { rows: u32, columns: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> packed: array<u32>;
fn byte_at(offset: u32) -> u32 { return (packed[offset / 4u] >> ((offset % 4u) * 8u)) & 255u; }
fn weight_at(index: u32) -> f32 {
    let block = (index / 32u) * 34u;
    // The two-byte scale never crosses a u32; extract it as one field for DX12 portability.
    let scale_bits = (packed[block / 4u] >> ((block % 4u) * 8u)) & 65535u;
    let scale = unpack2x16float(scale_bits).x;
    let code = byte_at(block + 2u + index % 32u);
    var quant = i32(code);
    if (code >= 128u) { quant -= 256; }
    return scale * f32(quant);
}
"""
Q8_0_DEQUANT_WGSL = _HEADER + """
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.rows * params.columns) { out[gid.x] = weight_at(gid.x); }
}
"""
Q8_0_GEMV_WGSL = _HEADER + """
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
""" + _REDUCTION + """
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let row = group.x;
    let lane = local.x;
    var sum = 0.0;
    for (var col = lane; col < params.columns; col += 64u) {
        sum += weight_at(row * params.columns + col) * input[col];
    }
    let total = reduce(sum, lane, false);
    if (lane == 0u) { out[row] = total; }
}
"""


def _packed(
    raw: Any, rows: int, k: int, *, block_bytes: int = BLOCK_BYTES,
    header_halves: int = 1, label: str = "Q8_0",
) -> np.ndarray:
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("rows must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k % BLOCK_ELEMENTS:
        raise ValueError("k must be a positive multiple of 32")
    if isinstance(raw, np.ndarray):
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise TypeError(f"packed {label} arrays must be one-dimensional uint8")
        packed = np.ascontiguousarray(raw)
    else:
        try:
            packed = np.frombuffer(raw, dtype=np.uint8)
        except (ValueError, TypeError) as exc:
            raise TypeError(f"packed {label} must be bytes-like or a uint8 array") from exc
    blocks = rows * k // BLOCK_ELEMENTS
    expected = blocks * block_bytes
    if packed.size != expected:
        raise ValueError(f"expected exactly {expected} {label} bytes, got {packed.size}")
    headers = np.ndarray((blocks, header_halves), dtype="<u2", buffer=packed, strides=(block_bytes, 2))
    if np.any((headers & 0x7C00) == 0x7C00):
        raise ValueError(f"{label} block scales must be finite FP16")
    return np.pad(packed, (0, (-packed.size) % 4)).view("<u4")


def _driver(driver: WgpuComputeDriver | None, adapter_index: int | None) -> WgpuComputeDriver:
    if driver is not None and adapter_index is not None:
        raise ValueError("pass driver or adapter_index, not both")
    return driver if driver is not None else get_wgpu_driver(adapter_index=adapter_index)


def _params(rows: int, k: int) -> np.ndarray:
    return np.array([rows, k, 0, 0], dtype=np.uint32)


def dequantize_q8_0(
    raw: Any, rows: int, k: int, *, adapter_index: int | None = None,
    driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    words = _packed(raw, rows, k)
    driver = _driver(driver, adapter_index)
    groups = (rows * k + 255) // 256
    if (groups > driver.device.limits["max-compute-workgroups-per-dimension"]
            or rows * k * 4 > driver.device.limits["max-storage-buffer-binding-size"]):
        raise ValueError("Q8_0 matrix exceeds selected device limits")
    pipeline = driver.compile_compute(Q8_0_DEQUANT_WGSL)
    buffers = []
    try:
        buffers.append(driver.create_storage_buffer(words))
        buffers.append(driver.create_empty_storage_buffer(rows * k * 4))
        buffers.append(driver.create_uniform_buffer(_params(rows, k)))
        driver.dispatch(pipeline, buffers, (groups, 1, 1))
        return driver.read_buffer(buffers[1], np.float32, (rows, k))
    finally:
        for buffer in buffers:
            buffer.destroy()


def q8_0_gemv(
    raw: Any, x: Any, rows: int, k: int, *, adapter_index: int | None = None,
    driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    """Upload packed blocks unchanged; no expanded CPU weight matrix is constructed."""
    words = _packed(raw, rows, k)
    vector = np.asarray(x, dtype=np.float32)
    if vector.shape != (k,) or not np.isfinite(vector).all():
        raise ValueError("input vector must have shape (k,) and finite FP32 values")
    driver = _driver(driver, adapter_index)
    if (rows > driver.device.limits["max-compute-workgroups-per-dimension"]
            or max(words.nbytes, vector.nbytes, rows * 4)
            > driver.device.limits["max-storage-buffer-binding-size"]):
        raise ValueError("Q8_0 matrix exceeds selected device limits")
    pipeline = driver.compile_compute(Q8_0_GEMV_WGSL)
    buffers = []
    try:
        buffers.append(driver.create_storage_buffer(words))
        buffers.append(driver.create_storage_buffer(np.ascontiguousarray(vector)))
        buffers.append(driver.create_empty_storage_buffer(rows * 4))
        buffers.append(driver.create_uniform_buffer(_params(rows, k)))
        driver.dispatch(pipeline, buffers, (rows, 1, 1))
        return driver.read_buffer(buffers[2], np.float32, (rows,))
    finally:
        for buffer in buffers:
            buffer.destroy()


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_161_q8_0.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_161_Q8_0_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
