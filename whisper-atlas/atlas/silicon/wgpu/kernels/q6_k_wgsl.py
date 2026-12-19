"""Fused GGML Q6_K dequantization and GEMV for universal WGSL adapters."""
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
BLOCK_BYTES = 210

Q6_K_GEMV_WGSL = r"""
struct Params { rows: u32, k: u32, blocks_per_row: u32, _pad: u32, };
@group(0) @binding(0) var<storage, read> packed: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
var<workgroup> sums: array<f32, 64>;
fn byte_at(word: u32, shift: u32, offset: u32) -> u32 {
    let absolute = shift + offset;
    let index = word + absolute / 4u;
    let bit = (absolute % 4u) * 8u;
    let value = packed[index] >> bit;
    if (bit == 24u) { return (value | (packed[index + 1u] << 8u)) & 255u; }
    return value & 255u;
}
@compute @workgroup_size(64)
fn q6_k_gemv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x; let lane = lid.x;
    if (row >= p.rows) { return; }
    var acc = 0.0; var i = lane;
    loop {
        if (i >= p.k) { break; }
        let bi = i / 256u; let j = i % 256u;
        let block_byte = (row * p.blocks_per_row + bi) * 210u;
        let base = block_byte / 4u;
        let shift = block_byte % 4u;
        let half = j / 128u; let local = j % 128u;
        let l = local % 32u; let quarter = local / 32u;
        let qlbase = half * 64u;
        let qhbase = 128u + half * 32u;
        let ql_index = qlbase + (local & 63u);
        let ql = byte_at(base, shift, ql_index);
        let qh = byte_at(base, shift, qhbase + l);
        let nibble_shift = (local / 64u) * 4u;
        let high_shift = quarter * 2u;
        let q = ((ql >> nibble_shift) & 15u) | (((qh >> high_shift) & 3u) << 4u);
        let scale_idx = half * 8u + (local / 32u) * 2u + ((local / 16u) & 1u);
        let scale_byte = byte_at(base, shift, 192u + scale_idx);
        var scale = i32(scale_byte);
        if (scale_byte >= 128u) { scale = scale - 256; }
        let d0 = byte_at(base, shift, 208u);
        let d1 = byte_at(base, shift, 209u);
        let d = unpack2x16float(d0 | (d1 << 8u)).x;
        acc = acc + x[i] * (d * f32(scale) * (f32(q) - 32.0));
        i = i + 64u;
    }
    sums[lane] = acc; workgroupBarrier();
    var stride = 32u;
    loop { if (stride == 0u) { break; } if (lane < stride) { sums[lane] = sums[lane] + sums[lane + stride]; } workgroupBarrier(); stride = stride >> 1u; }
    if (lane == 0u) { y[row] = sums[0]; }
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
    return np.ascontiguousarray(weights), np.ascontiguousarray(x), blocks_per_row


def dequantize_q6_k_cpu(packed: Any) -> np.ndarray:
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if raw.size == 0 or raw.size % BLOCK_BYTES:
        raise ValueError(f"packed Q6_K length must be a positive multiple of {BLOCK_BYTES}")
    out = np.empty((raw.size // BLOCK_BYTES, BLOCK_ELEMENTS), dtype=np.float32)
    for n, b in enumerate(raw.reshape(-1, BLOCK_BYTES)):
        ql, qh, scales = b[:128], b[128:192], b[192:208].view(np.int8)
        d = b[208:210].view('<f2')[0].astype(np.float32)
        for half in range(2):
            for l in range(32):
                ql0, ql1, h = int(ql[half*64+l]), int(ql[half*64+l+32]), int(qh[half*32+l])
                base, sb = half*128+l, half*8+(l//16)
                qs = ((ql0&15)|((h&3)<<4), (ql1&15)|(((h>>2)&3)<<4), (ql0>>4)|(((h>>4)&3)<<4), (ql1>>4)|(((h>>6)&3)<<4))
                for q in range(4):
                    out[n, base+q*32] = d * int(scales[sb+q*2]) * (qs[q]-32)
    return out.reshape(-1)


def q6_k_gemv_cpu(packed_weights: Any, input_vector: Any, rows: int, k: int) -> np.ndarray:
    weights, vector, blocks = _validate(packed_weights, input_vector, rows, k)
    decoded = dequantize_q6_k_cpu(weights).reshape(rows, blocks*BLOCK_ELEMENTS)
    return np.sum(decoded * vector[None, :], axis=1, dtype=np.float32)


def q6_k_gemv(packed_weights: Any, input_vector: Any, rows: int, k: int, *, driver=None) -> np.ndarray:
    weights, vector, blocks = _validate(packed_weights, input_vector, rows, k)
    compute = driver or get_wgpu_driver()
    out = compute.create_empty_storage_buffer(rows * 4)
    packed_buf = compute.create_storage_buffer(weights)
    x_buf = compute.create_storage_buffer(vector)
    params = compute.create_uniform_buffer(np.asarray([rows, k, blocks, 0], dtype=np.uint32))
    pipeline = compute.compile_compute(Q6_K_GEMV_WGSL, entry_point="q6_k_gemv")
    compute.dispatch(pipeline, [packed_buf, x_buf, out, params], (rows, 1, 1))
    return compute.read_buffer(out, np.float32, (rows,))


def main() -> int:
    import pytest
    test = Path(__file__).resolve().parents[4] / "tests" / "silicon" / "test_silicon_166_q6_k_wgsl.py"
    result = pytest.main([str(test), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_166_Q6_K_WGSL_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
