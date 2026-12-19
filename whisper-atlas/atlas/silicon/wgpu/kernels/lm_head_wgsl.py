"""SILICON-172: WGSL LM-Head quantized vocab projection & partial top-K argmax shader.

Fused final projection for quantized inference: hidden states
``[seq, dim]`` are multiplied by the Q8_0-quantized LM head
``[vocab, dim]`` (dequantizing on the fly, same GPU layout as
SILICON-173: u32-packed int8 pool + per-superblock f32 scales) into
workgroup memory, then a lane-0 repeated-argmax extraction produces
the partial top-k token ids and logits without ever materializing
the full logits matrix in a second pass. ``vocab <= 2048`` and
``top_k <= 16`` are the kernel's documented contract bounds.
CPU mirror (:func:`lm_head_cpu`) defines identical semantics.
"""
from __future__ import annotations

import numpy as np

from atlas.silicon.wgpu.quant_linear import dequantize_weight_q8
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

MAX_VOCAB = 2048
MAX_TOPK = 16
Q8_BLOCK = 32

LM_HEAD_WGSL = r"""
struct Params {
    seq: u32,
    vocab: u32,
    dim: u32,
    top_k: u32,
    words_per_row: u32,
    sb_per_row: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> hidden: array<f32>;
@group(0) @binding(1) var<storage, read> qpool: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> logits: array<f32>;
@group(0) @binding(4) var<storage, read_write> topk_ids: array<u32>;
@group(0) @binding(5) var<storage, read_write> topk_vals: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

var<workgroup> wg_logits: array<f32, 2048>;

@compute @workgroup_size(256)
fn lm_head_topk(@builtin(workgroup_id) wg_id: vec3<u32>,
                @builtin(local_invocation_id) lid_: vec3<u32>) {
    let row = wg_id.x;
    if (row >= params.seq) { return; }
    let lid = lid_.x;
    let dim = params.dim;
    let vocab = params.vocab;
    let hbase = row * dim;

    // Phase A: quantized projection for this row's tokens (strided).
    for (var v = lid; v < vocab; v += 256u) {
        let wbase = v * params.words_per_row;
        let sbase = v * params.sb_per_row;
        var acc: f32 = 0.0;
        for (var kk: u32 = 0u; kk < dim; kk++) {
            let word = qpool[wbase + kk / 4u];
            let byte = (word >> (8u * (kk % 4u))) & 0xFFu;
            var q: i32 = i32(byte);
            if (q >= 128) { q = q - 256; }
            let w = f32(q) * scales[sbase + kk / 32u];
            acc += hidden[hbase + kk] * w;
        }
        wg_logits[v] = acc;
        logits[row * vocab + v] = acc;
    }
    workgroupBarrier();

    // Phase B (lane 0): repeated argmax extraction into top-k slots.
    if (lid == 0u) {
        for (var slot: u32 = 0u; slot < params.top_k; slot++) {
            var best: u32 = 0u;
            var best_v: f32 = wg_logits[0];
            for (var v: u32 = 1u; v < vocab; v++) {
                if (wg_logits[v] > best_v) {
                    best_v = wg_logits[v];
                    best = v;
                }
            }
            topk_ids[row * params.top_k + slot] = best;
            topk_vals[row * params.top_k + slot] = best_v;
            wg_logits[best] = -1.0e30;
        }
    }
}
"""


class LmHeadError(ValueError):
    pass


def _validate(hidden, qpool, scales, top_k):
    hidden = np.asarray(hidden, dtype=np.float32)
    qpool = np.asarray(qpool, dtype=np.uint32)
    scales = np.asarray(scales, dtype=np.float32)
    if hidden.ndim != 2:
        raise LmHeadError(f"hidden must be [seq, dim], got {hidden.shape}")
    if qpool.ndim != 2 or scales.ndim != 2 or qpool.shape[0] != scales.shape[0]:
        raise LmHeadError("qpool/scales must be [vocab, ...] with matching rows")
    vocab = qpool.shape[0]
    dim = hidden.shape[1]
    if dim % Q8_BLOCK:
        raise LmHeadError(f"dim {dim} must be a multiple of {Q8_BLOCK} for Q8_0")
    if qpool.shape[1] * 4 != dim or scales.shape[1] * Q8_BLOCK != dim:
        raise LmHeadError(
            f"weight layout {qpool.shape}/{scales.shape} inconsistent with dim {dim}")
    if vocab > MAX_VOCAB:
        raise LmHeadError(f"vocab {vocab} exceeds MAX_VOCAB={MAX_VOCAB}")
    if not (1 <= int(top_k) <= MAX_TOPK):
        raise LmHeadError(f"top_k must be in 1..{MAX_TOPK}, got {top_k}")
    if top_k > vocab:
        raise LmHeadError(f"top_k {top_k} exceeds vocab {vocab}")
    return hidden, qpool, scales, vocab, dim


def lm_head_cpu(hidden, qpool, scales, *, top_k: int = 8):
    """NumPy mirror: returns (logits [seq, vocab], topk_ids, topk_vals)."""
    hidden, qpool, scales, vocab, dim = _validate(hidden, qpool, scales, top_k)
    weights = dequantize_weight_q8(qpool, scales, dim)  # [vocab, dim]
    logits = (hidden.astype(np.float64) @ weights.astype(np.float64).T).astype(np.float32)
    order = np.argsort(-logits, axis=1, kind="stable")[:, :top_k]
    vals = np.take_along_axis(logits, order, axis=1)
    return logits, order.astype(np.int64), vals


class WgpuLmHead:
    """Fused quantized LM-head projection + partial top-K argmax on wgpu."""

    def __init__(self, driver: WgpuComputeDriver):
        self._drv = driver
        self._pipeline = driver.compile_compute(LM_HEAD_WGSL, entry_point="lm_head_topk")

    def project(self, hidden, qpool, scales, *, top_k: int = 8,
                return_logits: bool = True):
        """Returns (topk_ids [seq,k] int64, topk_vals [seq,k] f32[, logits])."""
        hidden, qpool, scales, vocab, dim = _validate(hidden, qpool, scales, top_k)
        seq = hidden.shape[0]
        params = np.zeros(1, dtype=np.dtype([
            ("seq", "<u4"), ("vocab", "<u4"), ("dim", "<u4"), ("top_k", "<u4"),
            ("wpr", "<u4"), ("sb", "<u4"), ("p0", "<u4"), ("p1", "<u4")]))
        params["seq"], params["vocab"], params["dim"], params["top_k"] = \
            seq, vocab, dim, int(top_k)
        params["wpr"], params["sb"] = dim // 4, dim // Q8_BLOCK

        drv = self._drv
        bh = drv.create_storage_buffer(np.ascontiguousarray(hidden.reshape(-1)),
                                       read_only=True)
        bq = drv.create_storage_buffer(np.ascontiguousarray(qpool.reshape(-1)),
                                       read_only=True)
        bs = drv.create_storage_buffer(np.ascontiguousarray(scales.reshape(-1)),
                                       read_only=True)
        blogits = drv.create_empty_storage_buffer(max(4, seq * vocab * 4))
        bids = drv.create_empty_storage_buffer(max(4, seq * int(top_k) * 4))
        bvals = drv.create_empty_storage_buffer(max(4, seq * int(top_k) * 4))
        bp = drv.create_uniform_buffer(params)
        drv.dispatch(self._pipeline, [bh, bq, bs, blogits, bids, bvals, bp],
                     (seq, 1, 1))
        ids = drv.read_buffer(bids, np.uint32, (seq, int(top_k))).astype(np.int64)
        vals = drv.read_buffer(bvals, np.float32, (seq, int(top_k)))
        if not return_logits:
            return ids, vals
        logits = drv.read_buffer(blogits, np.float32, (seq, vocab))
        return ids, vals, logits


def get_lm_head(driver: WgpuComputeDriver | None = None) -> WgpuLmHead:
    drv = driver or get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    return WgpuLmHead(drv)


__all__ = [
    "LmHeadError", "MAX_VOCAB", "MAX_TOPK", "LM_HEAD_WGSL", "lm_head_cpu",
    "WgpuLmHead", "get_lm_head",
]
