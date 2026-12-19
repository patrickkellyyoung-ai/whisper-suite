"""Packed GGML Q4_0/Q4_1 fused GEMV with GPU-only weight expansion."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from atlas.silicon.wgpu.kernels.q8_0_wgsl import (
    Q8_0_DEQUANT_WGSL, Q8_0_GEMV_WGSL, _HEADER, _driver, _packed,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver

_Q4_HEADER = """
struct Params { rows: u32, columns: u32, qtype: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> packed: array<u32>;
fn half_at(offset: u32) -> f32 {
    let bits = (packed[offset / 4u] >> ((offset % 4u) * 8u)) & 65535u;
    return unpack2x16float(bits).x;
}
fn weight_at(index: u32) -> f32 {
    let block_bytes = select(18u, 20u, params.qtype == 1u);
    let header_bytes = select(2u, 4u, params.qtype == 1u);
    let block = (index / 32u) * block_bytes;
    let in_block = index % 32u;
    let payload = block + header_bytes + in_block % 16u;
    let shift = (payload % 4u) * 8u + select(0u, 4u, in_block >= 16u);
    let quant = (packed[payload / 4u] >> shift) & 15u;
    let scale = half_at(block);
    if (params.qtype == 0u) { return scale * (f32(quant) - 8.0); }
    return scale * f32(quant) + half_at(block + 2u);
}
"""
Q4_DEQUANT_WGSL = Q8_0_DEQUANT_WGSL.replace(_HEADER, _Q4_HEADER, 1)
Q4_GEMV_WGSL = Q8_0_GEMV_WGSL.replace(_HEADER, _Q4_HEADER, 1)


def _compute(
    raw: Any, rows: int, k: int, quant_type: str, vector: Any | None,
    driver: WgpuComputeDriver | None, adapter_index: int | None,
) -> np.ndarray:
    if quant_type not in ("q4_0", "q4_1"):
        raise ValueError("quant_type must be q4_0 or q4_1")
    mode = int(quant_type == "q4_1")
    words = _packed(raw, rows, k, block_bytes=18 + mode * 2, header_halves=1 + mode,
                    label=quant_type.upper())
    x = None if vector is None else np.asarray(vector, dtype=np.float32)
    if x is not None and (x.shape != (k,) or not np.isfinite(x).all()):
        raise ValueError("input vector must have shape (k,) and finite FP32 values")
    driver = _driver(driver, adapter_index)
    shape = (rows, k) if x is None else (rows,)
    groups = (rows * k + 255) // 256 if x is None else rows
    output_bytes = rows * k * 4 if x is None else rows * 4
    if (groups > driver.device.limits["max-compute-workgroups-per-dimension"]
            or max(words.nbytes, output_bytes, 0 if x is None else x.nbytes)
            > driver.device.limits["max-storage-buffer-binding-size"]):
        raise ValueError("Q4 inputs exceed selected device limits")
    pipeline = driver.compile_compute(Q4_DEQUANT_WGSL if x is None else Q4_GEMV_WGSL)
    buffers = []
    try:
        buffers.append(driver.create_storage_buffer(words))
        if x is not None:
            buffers.append(driver.create_storage_buffer(np.ascontiguousarray(x)))
        output = driver.create_empty_storage_buffer(output_bytes)
        buffers.append(output)
        buffers.append(driver.create_uniform_buffer(np.array([rows, k, mode, 0], dtype=np.uint32)))
        driver.dispatch(pipeline, buffers, (groups, 1, 1))
        return driver.read_buffer(output, np.float32, shape)
    finally:
        for buffer in buffers:
            buffer.destroy()


def dequantize_q4(
    raw: Any, rows: int, k: int, *, quant_type: str = "q4_0",
    adapter_index: int | None = None, driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    return _compute(raw, rows, k, quant_type, None, driver, adapter_index)


def q4_0_gemv(
    raw: Any, x: Any, rows: int, k: int, *, adapter_index: int | None = None,
    driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    if x is None:
        raise ValueError("input vector cannot be None")
    return _compute(raw, rows, k, "q4_0", x, driver, adapter_index)


def q4_1_gemv(
    raw: Any, x: Any, rows: int, k: int, *, adapter_index: int | None = None,
    driver: WgpuComputeDriver | None = None,
) -> np.ndarray:
    if x is None:
        raise ValueError("input vector cannot be None")
    return _compute(raw, rows, k, "q4_1", x, driver, adapter_index)


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_162_q4.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_162_Q4_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
