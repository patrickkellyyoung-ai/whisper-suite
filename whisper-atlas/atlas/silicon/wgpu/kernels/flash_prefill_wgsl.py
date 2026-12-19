"""Cross-GPU tiled online-softmax FlashAttention prefill in WGSL.

One workgroup computes one (batch, query head, query position) output. It
streams keys and values in tiles while maintaining stable online max/sum state,
supports GQA/MQA, causal prefix alignment and sliding windows, and never
materializes the quadratic attention score matrix.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[4]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

WORKGROUP_SIZE = 256
KEY_TILE = 16

FLASH_PREFILL_WGSL = r"""
struct Params {
    batch: u32,
    q_heads: u32,
    kv_heads: u32,
    q_len: u32,
    kv_len: u32,
    dim: u32,
    causal: u32,
    window: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> reduce: array<f32, 256>;
var<workgroup> state: array<f32, 3>; // running maximum, denominator, rescale alpha

@compute @workgroup_size(256)
fn flash_prefill(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_id) local: vec3<u32>) {
    let head = group.x;
    let batch = group.y;
    let qi = group.z;
    let lane = local.x;
    if (head >= params.q_heads || batch >= params.batch || qi >= params.q_len) { return; }

    let heads_per_kv = params.q_heads / params.kv_heads;
    let kv_head = head / heads_per_kv;
    var end = params.kv_len - 1u;
    if (params.causal != 0u) { end = params.kv_len - params.q_len + qi; }
    var start = 0u;
    if (params.window > 0u && params.window <= end + 1u) {
        start = end + 1u - params.window;
    }

    if (lane == 0u) {
        state[0] = -3.402823466e+38;
        state[1] = 0.0;
        state[2] = 0.0;
    }
    workgroupBarrier();
    let qbase = ((batch * params.q_heads + head) * params.q_len + qi) * params.dim;
    var acc = 0.0;
    var tile = start;
    loop {
        if (tile > end) { break; }
        let tile_end = min(tile + 16u, end + 1u);
        var token = tile;
        loop {
            if (token >= tile_end) { break; }
            let kbase = ((batch * params.kv_heads + kv_head) * params.kv_len + token) * params.dim;
            if (lane < params.dim) {
                reduce[lane] = query[qbase + lane] * keys[kbase + lane];
            } else {
                reduce[lane] = 0.0;
            }
            workgroupBarrier();
            var stride = 128u;
            loop {
                if (stride == 0u) { break; }
                if (lane < stride) { reduce[lane] = reduce[lane] + reduce[lane + stride]; }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            if (lane == 0u) {
                let score = reduce[0] * params.scale;
                let next_max = max(state[0], score);
                var alpha = 0.0;
                if (state[1] != 0.0) { alpha = exp(state[0] - next_max); }
                let beta = exp(score - next_max);
                state[0] = next_max;
                state[1] = alpha * state[1] + beta;
                state[2] = alpha;
                reduce[0] = beta;
            }
            workgroupBarrier();
            let alpha = state[2];
            let beta = reduce[0];
            let vbase = ((batch * params.kv_heads + kv_head) * params.kv_len + token) * params.dim;
            if (lane < params.dim) { acc = alpha * acc + beta * values[vbase + lane]; }
            workgroupBarrier();
            token = token + 1u;
        }
        tile = tile + 16u;
    }
    if (lane < params.dim) {
        let out_index = ((batch * params.q_heads + head) * params.q_len + qi) * params.dim + lane;
        output[out_index] = acc / state[1];
    }
}
"""


def _f32_tensor(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype != np.float32:
        raise TypeError(f"{name} must have dtype float32, got {arr.dtype}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(arr)


def flash_prefill_wgsl(q: Any, k: Any, v: Any, *, causal: bool = True,
                       sliding_window: int = 0, scale: float | None = None,
                       adapter_index: int | None = None,
                       driver: WgpuComputeDriver | None = None) -> np.ndarray:
    """Compute prefill attention for Q ``[B,Hq,Sq,D]`` and K/V ``[B,Hkv,Sk,D]``."""
    query, keys, values = _f32_tensor(q, "q"), _f32_tensor(k, "k"), _f32_tensor(v, "v")
    if query.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        raise ValueError("expected q [B,Hq,Sq,D] and k/v [B,Hkv,Sk,D]")
    batch, q_heads, q_len, dim = query.shape
    kb, kv_heads, kv_len, kd = keys.shape
    if min(batch, q_heads, q_len, dim, kv_heads, kv_len) <= 0:
        raise ValueError("attention dimensions must be positive")
    if kb != batch or values.shape != keys.shape or kd != dim:
        raise ValueError("q, k, and v shapes are incompatible")
    if q_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if dim > WORKGROUP_SIZE:
        raise ValueError(f"head dimension must be at most {WORKGROUP_SIZE}")
    if not isinstance(causal, bool):
        raise TypeError("causal must be bool")
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int) or sliding_window < 0:
        raise ValueError("sliding_window must be a nonnegative integer")
    if causal and kv_len < q_len:
        raise ValueError("causal prefill requires kv_len >= q_len")
    if driver is not None and adapter_index is not None:
        raise ValueError("pass either a driver or adapter_index, not both")
    factor = float(scale) if scale is not None else 1.0 / math.sqrt(dim)
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("scale must be finite and positive")

    drv = driver or get_wgpu_driver(adapter_index=adapter_index)
    output = np.empty_like(query)
    q_buf = drv.create_storage_buffer(query, read_only=True)
    k_buf = drv.create_storage_buffer(keys, read_only=True)
    v_buf = drv.create_storage_buffer(values, read_only=True)
    out_buf = drv.create_empty_storage_buffer(output.nbytes)
    params = np.zeros(1, dtype=np.dtype([
        ("batch", "<u4"), ("q_heads", "<u4"), ("kv_heads", "<u4"), ("q_len", "<u4"),
        ("kv_len", "<u4"), ("dim", "<u4"), ("causal", "<u4"), ("window", "<u4"),
        ("scale", "<f4"), ("pad0", "<u4"), ("pad1", "<u4"), ("pad2", "<u4"),
    ]))
    params["batch"], params["q_heads"], params["kv_heads"] = batch, q_heads, kv_heads
    params["q_len"], params["kv_len"], params["dim"] = q_len, kv_len, dim
    params["causal"], params["window"], params["scale"] = int(causal), sliding_window, factor
    params_buf = drv.create_uniform_buffer(params)
    pipeline = drv.compile_compute(FLASH_PREFILL_WGSL, entry_point="flash_prefill")
    drv.dispatch(pipeline, [q_buf, k_buf, v_buf, out_buf, params_buf], (q_heads, batch, q_len))
    return drv.read_buffer(out_buf, np.float32, output.shape)


def main() -> int:
    rng = np.random.default_rng(182)
    q = np.zeros((1, 1, 3, 8), dtype=np.float32)
    k = np.zeros((1, 1, 3, 8), dtype=np.float32)
    v = np.arange(24, dtype=np.float32).reshape(1, 1, 3, 8)
    actual = flash_prefill_wgsl(q, k, v, causal=True)
    expected = np.stack((v[0, 0, 0], v[0, 0, :2].mean(0), v[0, 0].mean(0))).reshape(1, 1, 3, 8)
    if actual.shape != q.shape or not np.allclose(actual, expected, atol=2e-5):
        raise RuntimeError(f"WGSL prefill smoke mismatch: max_diff={np.max(np.abs(actual - expected))}")
    print("SILICON182_FLASH_PREFILL_WGSL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
