"""WGSL flash-style causal prefill attention (chunked) and Python launcher.

Computes causal scaled-dot-product attention for a whole prompt in one pass, with no
T x T score matrix ever written out:

    out[i, h] = sum_{j <= i} softmax_j( q[i,h] . k[j,kvh] / sqrt(D) ) * v[j,kvh]

with grouped-query attention: query head h reads kv head kvh = h // (heads / kv_heads).

Layout (row-major, f32): q and out are [T][heads][D], k and v are [T][kv_heads][D], with
head dimension D = 64.

Algorithm (online softmax, flash-attention style):
    One workgroup per (query position i, query head h); 64 threads.
    Keys are processed in chunks of CH = 64 positions. Within a chunk:
      1. thread t computes the score of key (chunk_start + t) against q -> shared memory;
      2. every thread reads the chunk's scores, updates the running max m, rescales the
         running sum l and the running output o by exp(m_old - m_new), and adds the
         chunk's probabilities;
      3. thread t accumulates output dimension t across the chunk's values.
    Causal masking sets scores of keys j > i to -inf, so they contribute zero.
    Output is o / l after the last chunk.

Deliverable: whisper_atlas/atlas/native/runtime/wgsl_flash_prefill.py
"""
from __future__ import annotations

import math
import struct
import sys

import numpy as np

HEAD_DIM = 64
CHUNK = 64

WGSL_SOURCE = """
const D: u32 = 64u;
const CH: u32 = 64u;
const NEG: f32 = -1.0e30;

struct Params {
    t: u32,
    heads: u32,
    kv_heads: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> s_sh: array<f32, 64>;
var<workgroup> p_sh: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = wg.x;
    let h = wg.y;
    let tid = lid.x;
    if (i >= params.t || h >= params.heads) {
        return;
    }
    let group = params.heads / params.kv_heads;
    let kvh = h / group;
    let qbase = (i * params.heads + h) * D;
    let scale = 0.125; // 1 / sqrt(64)

    var m: f32 = NEG;
    var l: f32 = 0.0;
    var o: f32 = 0.0;

    for (var start: u32 = 0u; start <= i; start = start + CH) {
        let j = start + tid;
        let valid = j <= i;
        var s: f32 = NEG;
        if (valid) {
            let kbase = (j * params.kv_heads + kvh) * D;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < D; d = d + 1u) {
                dot = dot + q[qbase + d] * k[kbase + d];
            }
            s = dot * scale;
        }
        s_sh[tid] = s;
        workgroupBarrier();

        var cmax: f32 = NEG;
        for (var c: u32 = 0u; c < CH; c = c + 1u) {
            cmax = max(cmax, s_sh[c]);
        }
        let m_new = max(m, cmax);
        let corr = exp(m - m_new);
        var p: f32 = 0.0;
        if (valid) {
            p = exp(s - m_new);
        }
        p_sh[tid] = p;
        workgroupBarrier();

        var psum: f32 = 0.0;
        var pv: f32 = 0.0;
        for (var c: u32 = 0u; c < CH; c = c + 1u) {
            let pc = p_sh[c];
            psum = psum + pc;
            let jc = start + c;
            if (jc <= i) {
                pv = pv + pc * v[(jc * params.kv_heads + kvh) * D + tid];
            }
        }
        l = l * corr + psum;
        o = o * corr + pv;
        m = m_new;
        workgroupBarrier();
    }
    out[qbase + tid] = o / l;
}
"""


def attention_reference(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """CPU causal GQA attention. q: [T,H,D], k/v: [T,Hkv,D] -> [T,H,D]."""
    t, heads, d = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    out = np.zeros_like(q, dtype=np.float32)
    scale = 1.0 / math.sqrt(d)
    for i in range(t):
        for h in range(heads):
            kvh = h // group
            scores = k[: i + 1, kvh, :] @ q[i, h, :] * scale
            scores = scores - scores.max()
            w = np.exp(scores)
            w = w / w.sum()
            out[i, h, :] = w @ v[: i + 1, kvh, :]
    return out.astype(np.float32)


class FlashPrefill:
    """Runs the WGSL causal prefill attention on a WebGPU adapter."""

    def __init__(self, power_preference: str = "high-performance"):
        import wgpu

        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available")
        self.adapter_info = dict(adapter.info)
        self.device = adapter.request_device_sync()
        module = self.device.create_shader_module(code=WGSL_SOURCE)
        self._pipeline = self.device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )

    def attend(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        wgpu = self._wgpu
        q = np.ascontiguousarray(q, dtype=np.float32)
        k = np.ascontiguousarray(k, dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError("q, k and v must be 3-D [T, heads, D]")
        t, heads, d = q.shape
        if d != HEAD_DIM:
            raise ValueError(f"head dimension must be {HEAD_DIM}")
        if k.shape != v.shape or k.shape[0] != t or k.shape[2] != d:
            raise ValueError("k and v must be [T, kv_heads, D] matching q")
        kv_heads = k.shape[1]
        if kv_heads <= 0 or heads % kv_heads:
            raise ValueError("heads must be a multiple of kv_heads")
        if t <= 0:
            raise ValueError("sequence length must be positive")

        q_buf = self.device.create_buffer_with_data(data=q.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        k_buf = self.device.create_buffer_with_data(data=k.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        v_buf = self.device.create_buffer_with_data(data=v.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        out_size = t * heads * d * 4
        out_buf = self.device.create_buffer(
            size=out_size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )
        p_buf = self.device.create_buffer_with_data(
            data=struct.pack("<4I", t, heads, kv_heads, 0), usage=wgpu.BufferUsage.UNIFORM
        )
        bind = self.device.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": q_buf, "offset": 0, "size": q_buf.size}},
                {"binding": 1, "resource": {"buffer": k_buf, "offset": 0, "size": k_buf.size}},
                {"binding": 2, "resource": {"buffer": v_buf, "offset": 0, "size": v_buf.size}},
                {"binding": 3, "resource": {"buffer": out_buf, "offset": 0, "size": out_size}},
                {"binding": 4, "resource": {"buffer": p_buf, "offset": 0, "size": p_buf.size}},
            ],
        )
        enc = self.device.create_command_encoder()
        cpass = enc.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind)
        cpass.dispatch_workgroups(t, heads, 1)
        cpass.end()
        self.device.queue.submit([enc.finish()])
        data = self.device.queue.read_buffer(out_buf)
        return np.frombuffer(bytes(data), dtype=np.float32).reshape(t, heads, d).copy()


def main() -> int:
    """Self-check: 70 tokens (crosses a 64-key chunk), 4 query heads over 2 kv heads."""
    rng = np.random.default_rng(0)
    t, heads, kv_heads = 70, 4, 2
    q = rng.standard_normal((t, heads, HEAD_DIM)).astype(np.float32)
    k = rng.standard_normal((t, kv_heads, HEAD_DIM)).astype(np.float32)
    v = rng.standard_normal((t, kv_heads, HEAD_DIM)).astype(np.float32)
    got = FlashPrefill().attend(q, k, v)
    ref = attention_reference(q, k, v)
    assert got.shape == (t, heads, HEAD_DIM)
    assert np.allclose(got, ref, rtol=1e-3, atol=1e-3), float(np.abs(got - ref).max())
    print("WGSL_FLASH_PREFILL_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
