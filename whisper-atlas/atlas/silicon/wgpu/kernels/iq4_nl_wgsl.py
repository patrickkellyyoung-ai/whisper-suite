"""Cross-GPU fused GGML IQ4_NL LUT dequantization and GEMV in WGSL."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402
from atlas.silicon.ref_dequant import dequantize_iq4_nl  # noqa: E402

BLOCK_SIZE = 32
BLOCK_BYTES = 18
WORKGROUP_SIZE = 64

IQ4_NL_GEMV_WGSL = r"""
struct Params { rows: u32, k: u32, blocks_per_row: u32, _pad: u32, };

@group(0) @binding(0) var<storage, read> packed_weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_vector: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_vector: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const IQ4_NL: array<f32, 16> = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
       1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
);
var<workgroup> partial_sums: array<f32, 64>;

fn load_byte(byte_offset: u32) -> u32 {
    let word = packed_weights[byte_offset >> 2u];
    return (word >> ((byte_offset & 3u) * 8u)) & 255u;
}

@compute @workgroup_size(64)
fn iq4_nl_gemv(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(local_invocation_id) local: vec3<u32>) {
    let row = group.x;
    let lane = local.x;
    if (row >= params.rows) { return; }
    let row_base = row * params.blocks_per_row * 18u;
    var sum = 0.0;
    var index = lane;
    loop {
        if (index >= params.k) { break; }
        let block = index / 32u;
        let within = index % 32u;
        let block_base = row_base + block * 18u;
        let d_bits = load_byte(block_base) | (load_byte(block_base + 1u) << 8u);
        let d = unpack2x16float(d_bits).x;
        let packed = load_byte(block_base + 2u + (within & 15u));
        var code = packed & 15u;
        if (within >= 16u) { code = packed >> 4u; }
        sum = sum + d * IQ4_NL[code] * input_vector[index];
        index = index + 64u;
    }
    partial_sums[lane] = sum;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            partial_sums[lane] = partial_sums[lane] + partial_sums[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u) { output_vector[row] = partial_sums[0]; }
}
"""


def _validate(raw: Any, x: Any, rows: int, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError("rows must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k % BLOCK_SIZE:
        raise ValueError("k must be a positive multiple of 32")
    blocks_per_row = k // BLOCK_SIZE
    expected = rows * blocks_per_row * BLOCK_BYTES
    try:
        packed = (np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray)
                  else np.asarray(raw, dtype=np.uint8).reshape(-1))
    except (TypeError, ValueError) as exc:
        raise TypeError("raw IQ4_NL weights must be bytes-like or a uint8 array") from exc
    if packed.size != expected:
        raise ValueError(f"expected exactly {expected} IQ4_NL bytes, got {packed.size}")
    try:
        vector = np.asarray(x, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise TypeError("input vector must contain real numeric values") from exc
    if vector.shape != (k,):
        raise ValueError(f"input vector must have shape ({k},), got {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("input vector must contain only finite values")
    return np.ascontiguousarray(packed), np.ascontiguousarray(vector), blocks_per_row


def iq4_nl_gemv_wgsl(raw: Any, x: Any, rows: int, k: int, *,
                     adapter_index: int | None = None,
                     driver: WgpuComputeDriver | None = None) -> np.ndarray:
    """Compute packed IQ4_NL ``W @ x`` on a WebGPU adapter."""
    packed, vector, blocks_per_row = _validate(raw, x, rows, k)
    if driver is not None and adapter_index is not None:
        raise ValueError("pass either a driver or adapter_index, not both")
    drv = driver or get_wgpu_driver(adapter_index=adapter_index)
    padded = np.pad(packed, (0, (-packed.size) % 4)).view("<u4")
    weights_buf = drv.create_storage_buffer(padded, read_only=True)
    input_buf = drv.create_storage_buffer(vector, read_only=True)
    output_buf = drv.create_empty_storage_buffer(rows * np.dtype(np.float32).itemsize)
    params = np.zeros(1, dtype=np.dtype([("rows", "<u4"), ("k", "<u4"),
                                        ("blocks_per_row", "<u4"), ("pad", "<u4")]))
    params["rows"], params["k"], params["blocks_per_row"] = rows, k, blocks_per_row
    params_buf = drv.create_uniform_buffer(params)
    pipeline = drv.compile_compute(IQ4_NL_GEMV_WGSL, entry_point="iq4_nl_gemv")
    drv.dispatch(pipeline, [weights_buf, input_buf, output_buf, params_buf], (rows, 1, 1))
    return drv.read_buffer(output_buf, np.float32, (rows,))


def main() -> int:
    rng = np.random.default_rng(169)
    rows, k = 3, 96
    raw = rng.integers(0, 256, size=rows * (k // 32) * BLOCK_BYTES, dtype=np.uint8)
    raw[0:2] = np.frombuffer(np.float16(.01).tobytes(), dtype=np.uint8)
    x = rng.normal(0, .01, size=k).astype(np.float32)
    output = iq4_nl_gemv_wgsl(raw, x, rows, k)
    expected = np.asarray([
        np.dot(np.asarray(dequantize_iq4_nl(raw[r * (k // 32) * BLOCK_BYTES:
                                                (r + 1) * (k // 32) * BLOCK_BYTES].tobytes()), np.float32), x)
        for r in range(rows)
    ], dtype=np.float32)
    if output.shape != (rows,) or not np.isfinite(output).all() or not np.allclose(output, expected, atol=2e-4, rtol=2e-5):
        raise RuntimeError(f"IQ4_NL WGSL GEMV mismatch: max_diff={np.max(np.abs(output - expected))}")
    print("SILICON169_IQ4_NL_WGSL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
