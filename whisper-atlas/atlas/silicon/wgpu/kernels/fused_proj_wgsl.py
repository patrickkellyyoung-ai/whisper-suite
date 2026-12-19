"""SILICON-171: WGSL fused QKV triple-projection & Gate+Up dual-projection quantized shaders.

Two single-launch kernels over Q8_0 weights (SILICON-173 layout:
u32-packed int8 pool + per-superblock f32 scales, dequantized on the
fly, weights never materialized in f32 on device):

* ``qkv_f32`` — computes Q, K and V projections of the same hidden
  states in one dispatch. Outputs are packed ``[Q | K | V]``;
  per-projection pool offsets live in the uniform block, so GQA
  (``n_kv < n_q``) works without separate launches.
* ``gate_up_f32`` — fused SwiGLU gate/up: computes both projections
  and applies ``silu(gate) * up`` in-register, no intermediate
  tensors.

CPU mirrors (:func:`qkv_cpu`, :func:`gate_up_cpu`) define identical
semantics against dequantized weights. Zero llama.cpp.
"""
from __future__ import annotations

import numpy as np

from atlas.silicon.wgpu.quant_linear import (
    Q8_BLOCK, dequantize_weight_q8, quantize_weight_q8,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver


class FusedProjError(ValueError):
    pass


QKV_WGSL = r"""
struct Params {
    seq: u32,
    dim: u32,
    nq: u32,
    nkv: u32,
    words_per_row: u32,
    sb_per_row: u32,
    w_off_k: u32,
    w_off_v: u32,
    s_off_k: u32,
    s_off_v: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> qpool: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn dot_q8(x_row: u32, wbase_words: u32, sbase: u32) -> f32 {
    var acc: f32 = 0.0;
    for (var kk: u32 = 0u; kk < params.dim; kk++) {
        let word = qpool[wbase_words + kk / 4u];
        let byte = (word >> (8u * (kk % 4u))) & 0xFFu;
        var q: i32 = i32(byte);
        if (q >= 128) { q = q - 256; }
        let w = f32(q) * scales[sbase + kk / 32u];
        acc += x_in[x_row * params.dim + kk] * w;
    }
    return acc;
}

@compute @workgroup_size(64)
fn qkv_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let per_row = params.nq + 2u * params.nkv;
    let idx = gid.x;
    if (idx >= params.seq * per_row) { return; }
    let row = idx / per_row;
    let rem = idx % per_row;
    var acc: f32 = 0.0;
    if (rem < params.nq) {
        acc = dot_q8(row, rem * params.words_per_row, rem * params.sb_per_row);
        out[row * per_row + rem] = acc;
    } else if (rem < params.nq + params.nkv) {
        let c = rem - params.nq;
        acc = dot_q8(row, params.w_off_k + c * params.words_per_row,
                     params.s_off_k + c * params.sb_per_row);
        out[row * per_row + rem] = acc;
    } else {
        let c = rem - params.nq - params.nkv;
        acc = dot_q8(row, params.w_off_v + c * params.words_per_row,
                     params.s_off_v + c * params.sb_per_row);
        out[row * per_row + rem] = acc;
    }
}
"""

GATE_UP_WGSL = r"""
struct Params {
    seq: u32,
    dim: u32,
    inter: u32,
    words_per_row: u32,
    sb_per_row: u32,
    w_off_up: u32,
    s_off_up: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> qpool: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn dot_q8(x_row: u32, wbase_words: u32, sbase: u32) -> f32 {
    var acc: f32 = 0.0;
    for (var kk: u32 = 0u; kk < params.dim; kk++) {
        let word = qpool[wbase_words + kk / 4u];
        let byte = (word >> (8u * (kk % 4u))) & 0xFFu;
        var q: i32 = i32(byte);
        if (q >= 128) { q = q - 256; }
        let w = f32(q) * scales[sbase + kk / 32u];
        acc += x_in[x_row * params.dim + kk] * w;
    }
    return acc;
}

@compute @workgroup_size(64)
fn gate_up_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.seq * params.inter) { return; }
    let row = idx / params.inter;
    let col = idx % params.inter;
    let gate = dot_q8(row, col * params.words_per_row, col * params.sb_per_row);
    let up = dot_q8(row, params.w_off_up + col * params.words_per_row,
                    params.s_off_up + col * params.sb_per_row);
    let silu_gate = gate / (1.0 + exp(-gate));
    out[idx] = silu_gate * up;
}
"""


def _check_dim(dim: int) -> None:
    if dim % Q8_BLOCK:
        raise FusedProjError(f"dim {dim} must be a multiple of {Q8_BLOCK} for Q8_0")


def qkv_cpu(x, wq, wk, wv):
    """NumPy mirror: packed [Q | K | V] from dequantized f32 weights."""
    x = np.asarray(x, np.float32)
    if x.ndim != 2:
        raise FusedProjError(f"x must be [seq, dim], got {x.shape}")
    _check_dim(x.shape[1])
    blocks = []
    for w in (wq, wk, wv):
        qpool, scales = quantize_weight_q8(np.asarray(w, np.float32))
        blocks.append(x.astype(np.float64)
                      @ dequantize_weight_q8(qpool, scales, x.shape[1]).astype(np.float64).T)
    return np.concatenate(blocks, axis=1).astype(np.float32)


def gate_up_cpu(x, w_gate, w_up):
    """NumPy mirror: silu(x@Wg^T) * (x@Wu^T) with Q8_0-dequantized weights."""
    x = np.asarray(x, np.float32)
    if x.ndim != 2:
        raise FusedProjError(f"x must be [seq, dim], got {x.shape}")
    _check_dim(x.shape[1])
    outs = []
    for w in (w_gate, w_up):
        qpool, scales = quantize_weight_q8(np.asarray(w, np.float32))
        outs.append(x.astype(np.float64)
                    @ dequantize_weight_q8(qpool, scales, x.shape[1]).astype(np.float64).T)
    gate, up = outs
    return (gate / (1.0 + np.exp(-gate)) * up).astype(np.float32)


class _FusedBase:
    def __init__(self, driver: WgpuComputeDriver):
        self._drv = driver

    def _dispatch(self, wgsl, entry, buffers, out_binding, out_shape, groups,
                  uniforms):
        drv = self._drv
        pipeline = drv.compile_compute(wgsl, entry_point=entry)
        gpu, ordered = {}, []
        for binding in sorted(buffers):
            data = np.ascontiguousarray(buffers[binding])
            if binding in uniforms:
                gpu[binding] = drv.create_uniform_buffer(data)
            elif binding == out_binding:
                gpu[binding] = drv.create_empty_storage_buffer(max(4, data.nbytes))
            else:
                gpu[binding] = drv.create_storage_buffer(data, read_only=True)
            ordered.append(gpu[binding])
        drv.dispatch(pipeline, ordered, groups)
        return drv.read_buffer(gpu[out_binding], np.float32, out_shape)


class FusedQkvProjector(_FusedBase):
    """Single-launch QKV projection over three Q8_0 weight matrices."""

    def __init__(self, driver: WgpuComputeDriver):
        super().__init__(driver)
        self._pipeline = driver.compile_compute(QKV_WGSL, entry_point="qkv_f32")

    def project_quantized(self, x, wq, wk, wv):
        """wq/wk/wv are (qpool, scales) tuples from quantize_weight_q8."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise FusedProjError(f"x must be [seq, dim], got {x.shape}")
        _check_dim(x.shape[1])
        seq, dim = x.shape
        pools, scales_list = [], []
        words_rows, sb_rows = dim // 4, dim // Q8_BLOCK
        for name, (qpool, scales) in zip(("wq", "wk", "wv"), (wq, wk, wv)):
            qpool = np.asarray(qpool, dtype=np.uint32)
            scales = np.asarray(scales, dtype=np.float32)
            if qpool.ndim != 2 or qpool.shape[1] != words_rows \
                    or scales.shape != (qpool.shape[0], sb_rows):
                raise FusedProjError(f"{name} layout inconsistent with dim {dim}")
            pools.append(qpool.reshape(-1))
            scales_list.append(scales.reshape(-1))
        nq, nkv = pools[0].size // words_rows, pools[1].size // words_rows
        if pools[2].size // words_rows != nkv:
            raise FusedProjError("wk and wv must have the same row count (n_kv)")
        qpool_all = np.concatenate(pools)
        scales_all = np.concatenate(scales_list)
        params = np.zeros(1, dtype=np.dtype([
            ("seq", "<u4"), ("dim", "<u4"), ("nq", "<u4"), ("nkv", "<u4"),
            ("wpr", "<u4"), ("sb", "<u4"), ("wok", "<u4"), ("wov", "<u4"),
            ("sok", "<u4"), ("sov", "<u4")]))
        params["seq"], params["dim"], params["nq"], params["nkv"] = seq, dim, nq, nkv
        params["wpr"], params["sb"] = words_rows, sb_rows
        params["wok"] = nq * words_rows
        params["wov"] = params["wok"] + nkv * words_rows
        params["sok"] = nq * sb_rows
        params["sov"] = params["sok"] + nkv * sb_rows
        total = seq * (nq + 2 * nkv)
        out = self._dispatch(
            QKV_WGSL, "qkv_f32",
            {0: x.reshape(-1), 1: qpool_all, 2: scales_all,
             3: np.zeros(total, np.float32), 4: params},
            3, (seq, nq + 2 * nkv), ((total + 63) // 64, 1, 1), uniforms={4})
        return out[:, :nq], out[:, nq:nq + nkv], out[:, nq + nkv:]

    def project(self, x, wq_f32, wk_f32, wv_f32):
        """Convenience: quantize f32 weights on host, then project."""
        return self.project_quantized(
            x,
            quantize_weight_q8(np.asarray(wq_f32, np.float32)),
            quantize_weight_q8(np.asarray(wk_f32, np.float32)),
            quantize_weight_q8(np.asarray(wv_f32, np.float32)))


class FusedGateUpProjector(_FusedBase):
    """Single-launch silu(gate) * up dual projection over Q8_0 weights."""

    def __init__(self, driver: WgpuComputeDriver):
        super().__init__(driver)
        self._pipeline = driver.compile_compute(GATE_UP_WGSL, entry_point="gate_up_f32")

    def project_quantized(self, x, gate_q, up_q):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise FusedProjError(f"x must be [seq, dim], got {x.shape}")
        _check_dim(x.shape[1])
        seq, dim = x.shape
        words_rows, sb_rows = dim // 4, dim // Q8_BLOCK
        pools, scales_list = [], []
        for name, (qpool, scales) in zip(("gate", "up"), (gate_q, up_q)):
            qpool = np.asarray(qpool, dtype=np.uint32)
            scales = np.asarray(scales, dtype=np.float32)
            if qpool.ndim != 2 or qpool.shape[1] != words_rows \
                    or scales.shape != (qpool.shape[0], sb_rows):
                raise FusedProjError(f"{name} layout inconsistent with dim {dim}")
            pools.append(qpool.reshape(-1))
            scales_list.append(scales.reshape(-1))
        inter = pools[0].size // words_rows
        if pools[1].size // words_rows != inter:
            raise FusedProjError("gate and up must share the intermediate size")
        qpool_all = np.concatenate(pools)
        scales_all = np.concatenate(scales_list)
        params = np.zeros(1, dtype=np.dtype([
            ("seq", "<u4"), ("dim", "<u4"), ("inter", "<u4"), ("wpr", "<u4"),
            ("sb", "<u4"), ("wou", "<u4"), ("sou", "<u4"), ("p0", "<u4")]))
        params["seq"], params["dim"], params["inter"] = seq, dim, inter
        params["wpr"], params["sb"] = words_rows, sb_rows
        params["wou"] = inter * words_rows
        params["sou"] = inter * sb_rows
        total = seq * inter
        return self._dispatch(
            GATE_UP_WGSL, "gate_up_f32",
            {0: x.reshape(-1), 1: qpool_all, 2: scales_all,
             3: np.zeros(total, np.float32), 4: params},
            3, (seq, inter), ((total + 63) // 64, 1, 1), uniforms={4})

    def project(self, x, w_gate_f32, w_up_f32):
        return self.project_quantized(
            x,
            quantize_weight_q8(np.asarray(w_gate_f32, np.float32)),
            quantize_weight_q8(np.asarray(w_up_f32, np.float32)))


def get_fused_projectors(driver: WgpuComputeDriver | None = None):
    drv = driver or get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    return FusedQkvProjector(drv), FusedGateUpProjector(drv)


__all__ = [
    "FusedProjError", "QKV_WGSL", "GATE_UP_WGSL", "qkv_cpu", "gate_up_cpu",
    "FusedQkvProjector", "FusedGateUpProjector", "get_fused_projectors",
]
