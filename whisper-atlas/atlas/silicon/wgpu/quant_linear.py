"""SILICON-173: Unified wgpu quantized linear dispatcher (`wgpu_quant_linear`).

Executes ``y = x @ W^T`` where ``W`` is stored Q8_0-quantized
(per-32 superblock scales), dequantizing on the fly inside the WGSL
matmul kernel — weights never materialize in f32 on device. GPU
layout: int8 values bit-packed into a u32 pool plus one f32 scale
per (row, superblock); :func:`from_ggml_q8_0` converts canonical
GGUF Q8_0 blocks (f16 scale + 32 int8 = 34 bytes) into that layout.
CPU mirrors define the exact quantized arithmetic for parity tests.
Zero llama.cpp.
"""
from __future__ import annotations

import struct

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver
from atlas.silicon.wgpu.paged_kv_wgsl import quantize_q8

Q8_BLOCK = 32
GGML_Q8_0_BLOCK_BYTES = 34  # f16 scale + 32 x int8

QUANT_LINEAR_WGSL = r"""
struct Params {
    m: u32,
    n: u32,
    k: u32,
    words_per_row: u32,
    sb_per_row: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> qpool: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64)
fn quant_linear_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.m * params.n) { return; }
    let row = idx / params.n;
    let col = idx % params.n;
    let wbase = col * params.words_per_row;
    let sbase = col * params.sb_per_row;
    var acc: f32 = 0.0;
    for (var kk: u32 = 0u; kk < params.k; kk++) {
        let word = qpool[wbase + kk / 4u];
        let byte = (word >> (8u * (kk % 4u))) & 0xFFu;
        var q: i32 = i32(byte);
        if (q >= 128) { q = q - 256; }
        let w = f32(q) * scales[sbase + kk / 32u];
        acc += x_in[row * params.k + kk] * w;
    }
    y_out[idx] = acc;
}
"""


class QuantLinearError(ValueError):
    pass


def quantize_weight_q8(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """f32 weights [n, k] -> (qpool u32 packed, scales f32 [n, k/32])."""
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2:
        raise QuantLinearError(f"weights must be 2-D [n, k], got shape {w.shape}")
    n, k = w.shape
    if k % Q8_BLOCK:
        raise QuantLinearError(f"k={k} must be a multiple of {Q8_BLOCK} for Q8_0")
    qpool = np.zeros((n, k // 4), dtype=np.uint32)
    scales = np.zeros((n, k // Q8_BLOCK), dtype=np.float32)
    for r in range(n):
        q, s = quantize_q8(w[r])
        scales[r] = s
        packed = q.astype(np.uint8).reshape(-1, 4)
        qpool[r] = (packed[:, 0].astype(np.uint32)
                    | packed[:, 1].astype(np.uint32) << 8
                    | packed[:, 2].astype(np.uint32) << 16
                    | packed[:, 3].astype(np.uint32) << 24)
    return qpool, scales


def dequantize_weight_q8(qpool: np.ndarray, scales: np.ndarray, k: int) -> np.ndarray:
    """GPU-layout packed Q8_0 -> f32 weights [n, k] (CPU mirror)."""
    qpool = np.asarray(qpool, dtype=np.uint32)
    scales = np.asarray(scales, dtype=np.float32)
    n = qpool.shape[0]
    sb = k // Q8_BLOCK
    words = qpool.reshape(n, sb, Q8_BLOCK // 4)
    bytes_all = np.stack([(words >> (8 * i)) & 0xFF for i in range(4)], axis=-1)
    q = bytes_all.reshape(n, k).astype(np.int16)
    q = np.where(q >= 128, q - 256, q).astype(np.float64)
    expanded_scales = np.repeat(scales.astype(np.float64), Q8_BLOCK, axis=1)
    return (q * expanded_scales).astype(np.float32)


def from_ggml_q8_0(data: bytes, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert canonical GGUF Q8_0 blocks (f16 scale + int8[32]) to GPU layout.

    Returns (qpool u32 [rows, cols/4], scales f32 [rows, cols/32]) with
    scales widened from half precision (the GGUF storage format).
    """
    if rows < 1 or cols < 1 or cols % Q8_BLOCK:
        raise QuantLinearError(f"bad Q8_0 shape rows={rows} cols={cols}")
    blocks_per_row = cols // Q8_BLOCK
    expected = rows * blocks_per_row * GGML_Q8_0_BLOCK_BYTES
    if len(data) != expected:
        raise QuantLinearError(
            f"Q8_0 payload size {len(data)} != expected {expected} for {rows}x{cols}")
    qpool = np.zeros((rows, cols // 4), dtype=np.uint32)
    scales = np.zeros((rows, blocks_per_row), dtype=np.float32)
    offset = 0
    for r in range(rows):
        for sb in range(blocks_per_row):
            (scale_f16,) = struct.unpack_from("<e", data, offset)
            scales[r, sb] = np.float32(scale_f16)
            raw = np.frombuffer(data, dtype=np.uint8, count=Q8_BLOCK,
                                offset=offset + 2)
            packed = raw.reshape(-1, 4).astype(np.uint32)
            qpool[r, sb * 8:(sb + 1) * 8] = (
                packed[:, 0] | packed[:, 1] << 8 | packed[:, 2] << 16 | packed[:, 3] << 24)
            offset += GGML_Q8_0_BLOCK_BYTES
    return qpool, scales


def _uniform(m: int, n: int, k: int) -> np.ndarray:
    params = np.zeros(1, dtype=np.dtype([
        ("m", "<u4"), ("n", "<u4"), ("k", "<u4"), ("wpr", "<u4"),
        ("sb", "<u4"), ("p0", "<u4"), ("p1", "<u4"), ("p2", "<u4")]))
    params["m"], params["n"], params["k"] = m, n, k
    params["wpr"], params["sb"] = k // 4, k // Q8_BLOCK
    return params


class WgpuQuantLinear:
    """Dispatcher: f32 activations x Q8_0 weights -> f32 output, on wgpu."""

    def __init__(self, driver: WgpuComputeDriver):
        self._drv = driver
        self._pipeline = driver.compile_compute(QUANT_LINEAR_WGSL,
                                                entry_point="quant_linear_f32")

    def __call__(self, x: np.ndarray, qpool: np.ndarray, scales: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        qpool = np.ascontiguousarray(qpool, dtype=np.uint32)
        scales = np.ascontiguousarray(scales, dtype=np.float32)
        if x.ndim != 2 or qpool.ndim != 2 or scales.ndim != 2:
            raise QuantLinearError("x [m,k], qpool [n,k/4], scales [n,k/32] expected")
        m, k = x.shape
        n = qpool.shape[0]
        if qpool.shape[1] * 4 != k or scales.shape[1] * Q8_BLOCK != k:
            raise QuantLinearError(
                f"weight layout {qpool.shape}/{scales.shape} inconsistent with k={k}")
        drv = self._drv
        bx = drv.create_storage_buffer(x.reshape(-1), read_only=True)
        bq = drv.create_storage_buffer(qpool.reshape(-1), read_only=True)
        bs = drv.create_storage_buffer(scales.reshape(-1), read_only=True)
        by = drv.create_empty_storage_buffer(max(4, m * n * 4))
        bp = drv.create_uniform_buffer(_uniform(m, n, k))
        groups = ((m * n + 63) // 64, 1, 1)
        drv.dispatch(self._pipeline, [bx, bq, bs, by, bp], groups)
        return drv.read_buffer(by, np.float32, (m, n))

    def linear(self, x: np.ndarray, weights_f32: np.ndarray) -> np.ndarray:
        """Convenience: quantize host weights, then run the fused kernel."""
        qpool, scales = quantize_weight_q8(np.asarray(weights_f32, np.float32))
        if np.asarray(weights_f32).shape[1] != np.asarray(x).shape[1]:
            raise QuantLinearError("weights/x inner dimension mismatch")
        return self(x, qpool, scales)


def get_quant_linear(driver: WgpuComputeDriver | None = None) -> WgpuQuantLinear:
    drv = driver or get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    return WgpuQuantLinear(drv)


__all__ = [
    "QuantLinearError", "Q8_BLOCK", "GGML_Q8_0_BLOCK_BYTES", "QUANT_LINEAR_WGSL",
    "quantize_weight_q8", "dequantize_weight_q8", "from_ggml_q8_0",
    "WgpuQuantLinear", "get_quant_linear",
]
