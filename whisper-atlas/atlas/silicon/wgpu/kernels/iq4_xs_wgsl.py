"""Cross-backend fused GGML IQ4_XS dequantization and matrix-vector product.

The kernel reads each 136-byte / 256-weight GGML super-block directly from a
packed storage buffer, applies the IQ4_NL codebook and eight 6-bit sub-scales,
then accumulates one output row. No expanded weight matrix or llama.cpp path is
used. NVIDIA, Intel, AMD, Apple, and CPU execution are provided by the shared
WebGPU driver when their native backend is available.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

# Permit direct execution while avoiding stdlib-name collisions from this tree.
_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.silicon.wgpu_driver import get_wgpu_driver  # noqa: E402

BLOCK_ELEMENTS = 256
BLOCK_BYTES = 136
WORDS_PER_BLOCK = BLOCK_BYTES // 4

IQ4_XS_GEMV_WGSL = r"""
struct Params {
    rows: u32,
    k: u32,
    blocks_per_row: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> packed_weights: array<u32>;
@group(0) @binding(1) var<storage, read> input_vector: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_vector: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

const IQ4_NL: array<f32, 16> = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
       1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
);
var<workgroup> partial_sums: array<f32, 64>;

@compute @workgroup_size(64)
fn iq4_xs_gemv(@builtin(workgroup_id) workgroup_id: vec3<u32>,
               @builtin(local_invocation_id) local_id: vec3<u32>) {
    let row = workgroup_id.x;
    let lane = local_id.x;
    if (row >= params.rows) { return; }

    var sum = 0.0;
    var index = lane;
    loop {
        if (index >= params.k) { break; }
        let block_index = index / 256u;
        let in_block = index % 256u;
        let subblock = in_block / 32u;
        let within_subblock = in_block % 32u;
        let block_word = (row * params.blocks_per_row + block_index) * 34u;

        let header = packed_weights[block_word];
        let d = unpack2x16float(header).x;
        let scale_high = header >> 16u;
        let scale_lows = packed_weights[block_word + 1u];
        let packed_scale_byte = (scale_lows >> ((subblock / 2u) * 8u)) & 255u;
        let scale_low = (packed_scale_byte >> ((subblock % 2u) * 4u)) & 15u;
        let scale_hi = ((scale_high >> (subblock * 2u)) & 3u) << 4u;
        let scale = d * (f32(scale_low | scale_hi) - 32.0);

        let quant_byte_index = subblock * 16u + (within_subblock % 16u);
        let quant_word = packed_weights[block_word + 2u + quant_byte_index / 4u];
        let quant_byte = (quant_word >> ((quant_byte_index % 4u) * 8u)) & 255u;
        var code = quant_byte & 15u;
        if (within_subblock >= 16u) { code = quant_byte >> 4u; }
        sum = sum + input_vector[index] * scale * IQ4_NL[code];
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
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k % BLOCK_ELEMENTS:
        raise ValueError("k must be a positive multiple of 256")
    blocks = k // BLOCK_ELEMENTS
    expected = rows * blocks * BLOCK_BYTES
    try:
        packed = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else np.asarray(raw, dtype=np.uint8).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise TypeError("raw IQ4_XS weights must be bytes-like or a byte array") from exc
    if packed.size != expected:
        raise ValueError(f"expected exactly {expected} packed bytes for ({rows}, {k}), got {packed.size}")
    try:
        vector = np.asarray(x, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise TypeError("input vector must contain real numeric values") from exc
    if vector.ndim != 1 or vector.size != k:
        raise ValueError(f"input vector must have shape ({k},), got {vector.shape}")
    if not np.isfinite(vector).all():
        raise ValueError("input vector must contain only finite values")
    packed = np.ascontiguousarray(packed)
    return packed, np.ascontiguousarray(vector), blocks


def iq4_xs_gemv(raw: bytes | bytearray | memoryview | np.ndarray,
                x: Any, rows: int, k: int, *, adapter_index: int | None = None,
                driver: Any | None = None) -> np.ndarray:
    """Compute ``y = dequantize_iq4_xs(raw).reshape(rows, k) @ x`` on WebGPU.

    Packed bytes must be row-major GGML IQ4_XS super-blocks. Supplying an
    ``adapter_index`` selects a specific result of ``WgpuComputeDriver.list_adapters``;
    an already initialized driver may instead be passed directly for reuse.
    """
    packed, vector, blocks = _validate(raw, x, rows, k)
    if driver is not None and adapter_index is not None:
        raise ValueError("pass either driver or adapter_index, not both")
    drv = driver or get_wgpu_driver(adapter_index=adapter_index)
    packed_words = packed.view("<u4")
    weights_buffer = drv.create_storage_buffer(packed_words, read_only=True)
    input_buffer = drv.create_storage_buffer(vector, read_only=True)
    output_buffer = drv.create_empty_storage_buffer(rows * np.dtype(np.float32).itemsize)
    params = np.zeros(1, dtype=[("rows", "<u4"), ("k", "<u4"),
                                ("blocks_per_row", "<u4"), ("pad", "<u4")])
    params["rows"], params["k"], params["blocks_per_row"] = rows, k, blocks
    params_buffer = drv.create_uniform_buffer(params)
    pipeline = drv.compile_compute(IQ4_XS_GEMV_WGSL, entry_point="iq4_xs_gemv")
    drv.dispatch(pipeline, [weights_buffer, input_buffer, output_buffer, params_buffer],
                 (rows, 1, 1))
    return drv.read_buffer(output_buffer, np.float32, (rows,))


def main() -> int:
    rng = np.random.default_rng(168)
    packed = rng.integers(0, 256, size=BLOCK_BYTES, dtype=np.uint8)
    packed[:2] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8)
    x = rng.normal(0, 0.01, size=BLOCK_ELEMENTS).astype(np.float32)
    out = iq4_xs_gemv(packed, x, 1, BLOCK_ELEMENTS)
    if out.shape != (1,) or not np.isfinite(out).all():
        raise RuntimeError("IQ4_XS WGSL smoke produced an invalid result")
    print("SILICON168_IQ4_XS_WGSL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
