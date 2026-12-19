"""Fused GGML Q5_K (256 values / 176 bytes) WGSL dequant-GEMV.

Weights remain packed in a read-only GPU storage buffer. A workgroup owns one
matrix row, decodes 5-bit values and per-32 scale/min fields on demand, and
reduces products directly into one output value. No dequantized matrix is
materialized.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

BLOCK_ELEMENTS = 256
BLOCK_BYTES = 176

Q5_K_GEMV_WGSL = r"""
struct Params { rows: u32, k: u32, blocks_per_row: u32, _pad: u32, };
@group(0) @binding(0) var<storage, read> packed: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> sums: array<f32, 64>;

fn byte_at(word: u32, byte_offset: u32) -> u32 {
    return (packed[word + byte_offset / 4u] >> ((byte_offset % 4u) * 8u)) & 255u;
}
fn scale_min(word: u32, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(byte_at(word, 4u + j) & 63u, byte_at(word, 8u + j) & 63u);
    }
    let tail = byte_at(word, 8u + j);
    let scale_head = byte_at(word, j);
    let min_head = byte_at(word, 4u + j);
    return vec2<u32>((tail & 15u) | ((scale_head >> 6u) << 4u),
                     (tail >> 4u) | ((min_head >> 6u) << 4u));
}

@compute @workgroup_size(64)
fn q5_k_gemv(@builtin(workgroup_id) wid: vec3<u32>,
             @builtin(local_invocation_id) lid_: vec3<u32>) {
    let row = wid.x;
    let lane = lid_.x;
    if (row >= p.rows) { return; }
    var acc = 0.0;
    var i = lane;
    loop {
        if (i >= p.k) { break; }
        let block_index = i / 256u;
        let j = i % 256u;
        let block_word = (row * p.blocks_per_row + block_index) * 44u;
        let d = unpack2x16float(packed[block_word]).x;
        let dmin = unpack2x16float(packed[block_word]).y;
        let group = j / 64u;
        let in_group = j % 64u;
        let subblock = group * 2u + in_group / 32u;
        let sm = scale_min(block_word, subblock);
        let q_byte = byte_at(block_word, 48u + group * 32u + in_group % 32u);
        var quant = q_byte & 15u;
        if ((in_group / 32u) == 1u) { quant = q_byte >> 4u; }
        let high = byte_at(block_word, 16u + in_group % 32u);
        let bit = 1u << (group * 2u + in_group / 32u);
        if ((high & bit) != 0u) { quant += 16u; }
        let value = d * f32(sm.x) * f32(quant) - dmin * f32(sm.y);
        acc += x[i] * value;
        i += 64u;
    }
    sums[lane] = acc;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) { sums[lane] += sums[lane + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lane == 0u) { y[row] = sums[0]; }
}
"""


def _validate(packed: Any, vector: Any, rows: int, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError("rows must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k % BLOCK_ELEMENTS:
        raise ValueError(f"k must be a positive multiple of {BLOCK_ELEMENTS}")
    weights = (np.frombuffer(packed, dtype=np.uint8) if isinstance(packed, (bytes, bytearray, memoryview))
               else np.asarray(packed, dtype=np.uint8).reshape(-1))
    x = np.asarray(vector, dtype=np.float32).reshape(-1)
    blocks_per_row = k // BLOCK_ELEMENTS
    expected = rows * blocks_per_row * BLOCK_BYTES
    if weights.nbytes != expected:
        raise ValueError(f"packed weights have {weights.nbytes} bytes; expected {expected}")
    if x.size != k:
        raise ValueError(f"input vector has {x.size} elements; expected {k}")
    if not np.isfinite(x).all():
        raise ValueError("input vector contains NaN or infinity")
    return np.ascontiguousarray(weights), np.ascontiguousarray(x), blocks_per_row


def dequantize_q5_k_cpu(packed: Any) -> np.ndarray:
    """Independent NumPy Q5_K decoder, returning flattened float32 values."""
    raw = (np.frombuffer(packed, dtype=np.uint8) if isinstance(packed, (bytes, bytearray, memoryview))
           else np.asarray(packed, dtype=np.uint8).reshape(-1))
    if not raw.size or raw.size % BLOCK_BYTES:
        raise ValueError(f"packed Q5_K length must be a positive multiple of {BLOCK_BYTES}")
    blocks = raw.reshape(-1, BLOCK_BYTES)
    decoded = np.empty((len(blocks), BLOCK_ELEMENTS), dtype=np.float32)
    for bi, block in enumerate(blocks):
        d, dmin = np.frombuffer(block[:4].tobytes(), dtype="<f2").astype(np.float32)
        scales = block[4:16]
        high, quants = block[16:48], block[48:]
        for group in range(4):
            for half in range(2):
                sb = group * 2 + half
                if sb < 4:
                    scale, minimum = int(scales[sb] & 63), int(scales[sb + 4] & 63)
                else:
                    scale = int((scales[sb + 4] & 15) | ((scales[sb - 4] >> 6) << 4))
                    minimum = int((scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4))
                nibble = (quants[group * 32:group * 32 + 32] & 15) if half == 0 else (quants[group * 32:group * 32 + 32] >> 4)
                high_bit = (high & (1 << (group * 2 + half))) != 0
                q = nibble.astype(np.float32) + high_bit.astype(np.float32) * 16.0
                start = group * 64 + half * 32
                decoded[bi, start:start + 32] = d * scale * q - dmin * minimum
    return decoded.reshape(-1)


def q5_k_gemv_cpu(packed_weights: Any, input_vector: Any, rows: int, k: int) -> np.ndarray:
    weights, vector, blocks_per_row = _validate(packed_weights, input_vector, rows, k)
    matrix = dequantize_q5_k_cpu(weights).reshape(rows, blocks_per_row * BLOCK_ELEMENTS)
    return np.sum(matrix * vector[None, :], axis=1, dtype=np.float32)


def q5_k_gemv(packed_weights: Any, input_vector: Any, rows: int, k: int,
              *, driver: WgpuComputeDriver | None = None) -> np.ndarray:
    """Run fused packed Q5_K matrix-vector projection on a wgpu adapter."""
    weights, vector, blocks_per_row = _validate(packed_weights, input_vector, rows, k)
    compute = driver or get_wgpu_driver()
    packed_buffer = compute.create_storage_buffer(weights)
    vector_buffer = compute.create_storage_buffer(vector)
    output = compute.create_empty_storage_buffer(rows * 4)
    params = compute.create_uniform_buffer(np.asarray([rows, k, blocks_per_row, 0], np.uint32))
    pipeline = compute.compile_compute(Q5_K_GEMV_WGSL, entry_point="q5_k_gemv")
    compute.dispatch(pipeline, [packed_buffer, vector_buffer, output, params], (rows, 1, 1))
    return compute.read_buffer(output, np.float32, (rows,))


def main() -> int:
    import pytest
    test_file = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_165_q5_k_wgsl.py"
    result = pytest.main([str(test_file), "-q", "-s", "-p", "no:cacheprovider"])
    if result != pytest.ExitCode.OK:
        return int(result)
    print("SILICON-165 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
