"""WGSL single-token FlashAttention decode for MHA, GQA, MQA and windows.

Each workgroup owns one batch/query-head and performs numerically stable
online softmax over the KV cache. It stores no score or probability matrix.
Inputs are float32 arrays laid out as Q ``[B,Hq,D]`` and K/V
``[B,Hkv,S,D]``. The NumPy reference path is useful on machines without a GPU.
"""
from __future__ import annotations

import math

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

MAX_HEAD_DIM = 256

FLASH_DECODE_WGSL = r"""
struct Params {
    batch: u32,
    q_heads: u32,
    kv_heads: u32,
    seq: u32,
    dim: u32,
    window: u32,
    scale: f32,
    _pad: u32,
};
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> partial: array<f32, 256>;
var<workgroup> state: array<f32, 3>; // running maximum, denominator, old-state scale

@compute @workgroup_size(256)
fn flash_decode_f32(@builtin(workgroup_id) group: vec3<u32>,
                    @builtin(local_invocation_id) lane_: vec3<u32>) {
    let hq = group.x;
    let batch = group.y;
    let lane = lane_.x;
    if (hq >= params.q_heads || batch >= params.batch) { return; }
    let group_size = params.q_heads / params.kv_heads;
    let hkv = hq / group_size;
    let start = select(0u, params.seq - min(params.seq, params.window), params.window > 0u);
    if (lane == 0u) {
        state[0] = -3.402823466e+38;
        state[1] = 0.0;
        state[2] = 0.0;
    }
    workgroupBarrier();
    var accumulator = 0.0;
    for (var t = start; t < params.seq; t += 1u) {
        let qbase = (batch * params.q_heads + hq) * params.dim;
        let kvbase = ((batch * params.kv_heads + hkv) * params.seq + t) * params.dim;
        var product = 0.0;
        if (lane < params.dim) { product = q[qbase + lane] * k[kvbase + lane]; }
        partial[lane] = product;
        workgroupBarrier();
        var stride = 128u;
        loop {
            if (stride == 0u) { break; }
            if (lane < stride) { partial[lane] += partial[lane + stride]; }
            workgroupBarrier();
            stride = stride / 2u;
        }
        if (lane == 0u) {
            let score = partial[0] * params.scale;
            let next_max = max(state[0], score);
            let alpha = select(exp(state[0] - next_max), 0.0, state[1] == 0.0);
            let beta = exp(score - next_max);
            state[0] = next_max;
            state[1] = alpha * state[1] + beta;
            state[2] = alpha;
            partial[0] = beta;
        }
        workgroupBarrier();
        if (lane < params.dim) {
            let value = v[kvbase + lane];
            accumulator = state[2] * accumulator + partial[0] * value;
        }
        workgroupBarrier();
    }
    if (lane < params.dim) {
        output[(batch * params.q_heads + hq) * params.dim + lane] = accumulator / state[1];
    }
}
"""


class FlashDecodeError(ValueError):
    """Invalid decode attention inputs."""


def _validate(q, k, v, sliding_window: int, scale: float | None):
    q, k, v = (np.asarray(x, dtype=np.float32) for x in (q, k, v))
    if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
        raise FlashDecodeError("expected Q [B,Hq,D] and K/V [B,Hkv,S,D]")
    batch, heads, dim = q.shape
    kb, kv_heads, seq, kd = k.shape
    if min(batch, heads, kv_heads, seq, dim) <= 0 or kb != batch or v.shape != k.shape or kd != dim:
        raise FlashDecodeError("Q, K, and V shapes are incompatible or empty")
    if heads % kv_heads:
        raise FlashDecodeError("query head count must be divisible by KV head count")
    if dim > MAX_HEAD_DIM:
        raise FlashDecodeError(f"head dimension must be at most {MAX_HEAD_DIM}")
    if type(sliding_window) is not int or sliding_window < 0:
        raise FlashDecodeError("sliding_window must be a nonnegative integer")
    factor = float(scale) if scale is not None else 1.0 / math.sqrt(dim)
    if not math.isfinite(factor) or factor <= 0:
        raise FlashDecodeError("scale must be finite and positive")
    if not (np.isfinite(q).all() and np.isfinite(k).all() and np.isfinite(v).all()):
        raise FlashDecodeError("Q, K, and V must contain only finite values")
    return q, k, v, factor


def flash_decode_reference(q, k, v, *, sliding_window: int = 0,
                           scale: float | None = None) -> np.ndarray:
    """Compute a NumPy reference with stable softmax for decode attention."""
    q, k, v, factor = _validate(q, k, v, sliding_window, scale)
    batch, heads, dim = q.shape
    kv_heads, seq = k.shape[1:3]
    group_size = heads // kv_heads
    start = max(0, seq - sliding_window) if sliding_window else 0
    out = np.empty_like(q)
    for b in range(batch):
        for h in range(heads):
            kh = h // group_size
            scores = k[b, kh, start:] @ q[b, h] * factor
            scores -= scores.max()
            weights = np.exp(scores)
            weights /= weights.sum()
            out[b, h] = weights @ v[b, kh, start:]
    return out


def flash_decode(q, k, v, *, sliding_window: int = 0,
                 scale: float | None = None,
                 driver: WgpuComputeDriver | None = None) -> np.ndarray:
    """Run WGSL decode on the selected cross-GPU adapter and return ``[B,Hq,D]``."""
    q, k, v, factor = _validate(q, k, v, sliding_window, scale)
    drv = driver or get_wgpu_driver()
    batch, heads, dim = q.shape
    kv_heads, seq = k.shape[1:3]
    params = np.zeros(8, dtype=np.uint32)
    params[:6] = [batch, heads, kv_heads, seq, dim, sliding_window]
    params.view(np.float32)[6] = np.float32(factor)
    qbuf = drv.create_storage_buffer(q.reshape(-1))
    kbuf = drv.create_storage_buffer(k.reshape(-1))
    vbuf = drv.create_storage_buffer(v.reshape(-1))
    outbuf = drv.create_empty_storage_buffer(q.nbytes)
    pbuf = drv.create_uniform_buffer(params)
    pipeline = drv.compile_compute(FLASH_DECODE_WGSL, "flash_decode_f32")
    drv.dispatch(pipeline, [qbuf, kbuf, vbuf, outbuf, pbuf], (heads, batch, 1))
    return drv.read_buffer(outbuf, np.float32, q.shape)


def main() -> int:
    driver = get_wgpu_driver()
    q = np.zeros((1, 2, 8), np.float32)
    k = np.zeros((1, 1, 3, 8), np.float32)
    v = np.arange(24, dtype=np.float32).reshape(1, 1, 3, 8)
    actual = flash_decode(q, k, v, driver=driver)
    expected = flash_decode_reference(q, k, v)
    if not np.allclose(actual, expected, rtol=1e-5, atol=1e-5):
        raise RuntimeError("WGSL decode smoke mismatch")
    print(f"SILICON-181 PASS ({driver.info.device} / {driver.info.backend_type})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
