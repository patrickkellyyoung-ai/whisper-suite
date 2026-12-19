"""Fused GGML Q4_K (256 values / 144 bytes) WGSL matrix-vector multiply.

Packed weights stay in a storage buffer. Each workgroup computes one output
row, decodes Q4_K's eight 32-value scale/min sub-blocks on the fly, and reduces
the products without materializing a dequantized weight matrix.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.silicon.wgpu_driver import get_wgpu_driver  # noqa: E402

BLOCK_ELEMENTS = 256
BLOCK_BYTES = 144

Q4_K_GEMV_WGSL = r"""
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
var<workgroup> partial_sums: array<f32, 64>;

fn packed_byte(block_word: u32, byte_offset: u32) -> u32 {
    let word = packed_weights[block_word + byte_offset / 4u];
    return (word >> ((byte_offset % 4u) * 8u)) & 255u;
}

fn scale_min(block_word: u32, subblock: u32) -> vec2<u32> {
    if (subblock < 4u) {
        let scale = packed_byte(block_word, 4u + subblock) & 63u;
        let minimum = packed_byte(block_word, 8u + subblock) & 63u;
        return vec2<u32>(scale, minimum);
    }
    let scale_tail = packed_byte(block_word, 8u + subblock);
    let scale_head = packed_byte(block_word, subblock);
    let minimum_head = packed_byte(block_word, 4u + subblock);
    let scale = (scale_tail & 15u) | ((scale_head >> 6u) << 4u);
    let minimum = (scale_tail >> 4u) | ((minimum_head >> 6u) << 4u);
    return vec2<u32>(scale, minimum);
}

@compute @workgroup_size(64)
fn q4_k_gemv(@builtin(workgroup_id) workgroup_id: vec3<u32>,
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
        let block_word = (row * params.blocks_per_row + block_index) * 36u;
        let d_pair = unpack2x16float(packed_weights[block_word]);
        let scale_and_min = scale_min(block_word, subblock);
        let scaled = d_pair.x * f32(scale_and_min.x);
        let minimum = d_pair.y * f32(scale_and_min.y);
        let q_byte_offset = 16u + (subblock / 2u) * 32u + (in_block % 32u);
        let packed_q = packed_byte(block_word, q_byte_offset);
        var quant = packed_q & 15u;
        if ((subblock & 1u) == 1u) { quant = packed_q >> 4u; }
        sum = sum + input_vector[index] * (scaled * f32(quant) - minimum);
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


def _validate(packed: Any, vector: Any, rows: int, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError("rows must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k % BLOCK_ELEMENTS:
        raise ValueError(f"k must be a positive multiple of {BLOCK_ELEMENTS}")
    weights = np.asarray(packed, dtype=np.uint8).reshape(-1)
    x = np.asarray(vector, dtype=np.float32).reshape(-1)
    blocks_per_row = k // BLOCK_ELEMENTS
    expected = rows * blocks_per_row * BLOCK_BYTES
    if weights.nbytes != expected:
        raise ValueError(f"packed weights have {weights.nbytes} bytes; expected {expected}")
    if x.size != k:
        raise ValueError(f"input vector has {x.size} elements; expected {k}")
    if not np.isfinite(x).all():
        raise ValueError("input vector contains NaN or infinity")
    if weights.ctypes.data % 4:
        weights = weights.copy()
    if x.ctypes.data % 4:
        x = x.copy()
    return np.ascontiguousarray(weights), np.ascontiguousarray(x), blocks_per_row


def _scale_min_cpu(scales: np.ndarray, subblock: int) -> tuple[int, int]:
    if subblock < 4:
        return int(scales[subblock] & 63), int(scales[subblock + 4] & 63)
    scale = int((scales[subblock + 4] & 15) | ((scales[subblock - 4] >> 6) << 4))
    minimum = int((scales[subblock + 4] >> 4) | ((scales[subblock] >> 6) << 4))
    return scale, minimum


def dequantize_q4_k_cpu(packed: Any) -> np.ndarray:
    """Reference decoder for packed Q4_K blocks, used for CPU parity checks."""
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if raw.size == 0 or raw.size % BLOCK_BYTES:
        raise ValueError(f"packed Q4_K length must be a positive multiple of {BLOCK_BYTES}")
    blocks = raw.reshape(-1, BLOCK_BYTES)
    output = np.empty((len(blocks), BLOCK_ELEMENTS), dtype=np.float32)
    for block_index, block in enumerate(blocks):
        d = np.frombuffer(block[0:2].tobytes(), dtype="<f2")[0].astype(np.float32)
        dmin = np.frombuffer(block[2:4].tobytes(), dtype="<f2")[0].astype(np.float32)
        scales = block[4:16]
        qs = block[16:]
        for subblock in range(8):
            scale, minimum = _scale_min_cpu(scales, subblock)
            row_base = subblock * 32
            quant_base = (subblock // 2) * 32
            if subblock & 1:
                quant = qs[quant_base:quant_base + 32] >> 4
            else:
                quant = qs[quant_base:quant_base + 32] & 15
            output[block_index, row_base:row_base + 32] = d * scale * quant.astype(np.float32) - dmin * minimum
    return output.reshape(-1)


def q4_k_gemv(packed_weights: Any, input_vector: Any, rows: int, k: int, *, driver=None) -> np.ndarray:
    """Execute ``output = Q4_K[rows,k] @ input_vector[k]`` on a live wgpu adapter."""
    weights, vector, blocks_per_row = _validate(packed_weights, input_vector, rows, k)
    compute = driver or get_wgpu_driver()
    output = compute.create_empty_storage_buffer(rows * np.dtype(np.float32).itemsize)
    packed_buffer = compute.create_storage_buffer(weights)
    vector_buffer = compute.create_storage_buffer(vector)
    params = np.asarray([rows, k, blocks_per_row, 0], dtype=np.uint32)
    params_buffer = compute.create_uniform_buffer(params)
    pipeline = compute.compile_compute(Q4_K_GEMV_WGSL, entry_point="q4_k_gemv")
    compute.dispatch(pipeline, [packed_buffer, vector_buffer, output, params_buffer], (rows, 1, 1))
    return compute.read_buffer(output, np.float32, (rows,))


def q4_k_gemv_cpu(packed_weights: Any, input_vector: Any, rows: int, k: int) -> np.ndarray:
    """Deterministic CPU oracle implementing the same fused row projection."""
    weights, vector, blocks_per_row = _validate(packed_weights, input_vector, rows, k)
    decoded = dequantize_q4_k_cpu(weights).reshape(rows, blocks_per_row * BLOCK_ELEMENTS)
    return np.sum(decoded * vector[np.newaxis, :], axis=1, dtype=np.float32)


def main() -> int:
    import pytest

    test_file = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_164_q4_k_wgsl.py"
    result = pytest.main([str(test_file), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_164_Q4_K_WGSL_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
