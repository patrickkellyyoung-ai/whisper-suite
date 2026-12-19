"""WGSL flash-style GQA/MQA single-token decode attention (ATLAS3-047-R2).

Decode attention for one new token, over a KV cache of ``ctx_len`` past tokens.
Query heads are grouped over KV heads: with H query heads and KV key/value heads,
query head h reads KV head h // (H / KV). KV = 1 is multi-query attention and
KV = H is standard multi-head attention.

Per query head the shader runs an online (flash-style) softmax over the cache in a
single pass, keeping a running max m, running sum l and a head_dim accumulator:

    s   = q . k_t / sqrt(D)
    m'  = max(m, s);  c = exp(m - m');  p = exp(s - m')
    l   = l * c + p;  acc = acc * c + p * v_t;  m = m'
    out = acc / l

No score matrix is materialised. One invocation owns one query head.

Layout: K and V caches are [KV, cap, D] row-major, where ``cap`` is the cache
capacity and only the first ``ctx_len`` positions are read.

``decode_attention(q, k_cache, v_cache, ctx_len)`` returns [H, D] float32.
"""

from __future__ import annotations

import numpy as np

WORKGROUP = 64
MAX_HEAD_DIM = 128

WGSL_GQA_DECODE = """
@group(0) @binding(0) var<storage, read> q: array<f32>;        // [H, D]
@group(0) @binding(1) var<storage, read> kc: array<f32>;       // [KV, cap, D]
@group(0) @binding(2) var<storage, read> vc: array<f32>;       // [KV, cap, D]
@group(0) @binding(3) var<storage, read_write> out: array<f32>; // [H, D]
@group(0) @binding(4) var<storage, read> params: array<u32>;  // [H, KV, D, ctx_len, cap]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    let n_heads = params[0];
    if (h >= n_heads) {
        return;
    }
    let n_kv = params[1];
    let dim = params[2];
    let ctx_len = params[3];
    let cap = params[4];
    let group = n_heads / n_kv;
    let kv = h / group;
    let scale = inverseSqrt(f32(dim));

    var acc: array<f32, 128>;
    for (var d: u32 = 0u; d < dim; d = d + 1u) {
        acc[d] = 0.0;
    }
    var m: f32 = -1.0e30;
    var l: f32 = 0.0;

    for (var t: u32 = 0u; t < ctx_len; t = t + 1u) {
        let kbase = (kv * cap + t) * dim;
        var dot_qk: f32 = 0.0;
        for (var d: u32 = 0u; d < dim; d = d + 1u) {
            dot_qk = dot_qk + q[h * dim + d] * kc[kbase + d];
        }
        let s = dot_qk * scale;
        let m_new = max(m, s);
        let c = exp(m - m_new);
        let p = exp(s - m_new);
        l = l * c + p;
        for (var d: u32 = 0u; d < dim; d = d + 1u) {
            acc[d] = acc[d] * c + p * vc[kbase + d];
        }
        m = m_new;
    }
    for (var d: u32 = 0u; d < dim; d = d + 1u) {
        out[h * dim + d] = acc[d] / l;
    }
}
"""


class GqaDecodeError(ValueError):
    """Raised for shape, head-grouping or cache-length problems."""


def validate(q, k_cache, v_cache, ctx_len: int):
    if q.ndim != 2:
        raise GqaDecodeError("q must be [H, D]")
    n_heads, dim = q.shape
    if k_cache.ndim != 3 or v_cache.ndim != 3:
        raise GqaDecodeError("caches must be [KV, cap, D]")
    n_kv, cap, kd = k_cache.shape
    if v_cache.shape != k_cache.shape or kd != dim:
        raise GqaDecodeError("K and V caches must match and share head_dim with q")
    if n_heads <= 0 or n_kv <= 0 or dim <= 0 or dim > MAX_HEAD_DIM:
        raise GqaDecodeError(f"need positive head counts and head_dim in 1..{MAX_HEAD_DIM}")
    if n_heads % n_kv:
        raise GqaDecodeError("query heads must be a multiple of KV heads")
    if not isinstance(ctx_len, int) or isinstance(ctx_len, bool) or not (1 <= ctx_len <= cap):
        raise GqaDecodeError(f"ctx_len must be an integer in 1..{cap}")
    for name, arr in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache)):
        if arr.dtype != np.float32:
            raise GqaDecodeError(f"{name} must be float32")
        if not np.all(np.isfinite(arr)):
            raise GqaDecodeError(f"{name} contains non-finite values")
    return n_heads, n_kv, dim, cap


def reference(q, k_cache, v_cache, ctx_len: int) -> np.ndarray:
    """float64 reference: explicit softmax attention per query head."""
    n_heads, dim = q.shape
    n_kv = k_cache.shape[0]
    group = n_heads // n_kv
    out = np.zeros((n_heads, dim), dtype=np.float64)
    for h in range(n_heads):
        kv = h // group
        keys = k_cache[kv, :ctx_len].astype(np.float64)
        vals = v_cache[kv, :ctx_len].astype(np.float64)
        scores = keys @ q[h].astype(np.float64) / np.sqrt(dim)
        scores -= scores.max()
        w = np.exp(scores)
        w /= w.sum()
        out[h] = w @ vals
    return out


class GqaDecodeKernel:
    def __init__(self, power_preference: str = "high-performance") -> None:
        try:
            import wgpu  # type: ignore
        except ImportError as exc:
            raise GqaDecodeError("the wgpu package is required") from exc
        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise GqaDecodeError("no WebGPU adapter available")
        self.adapter_name = adapter.info.get("device", "")
        self._device = adapter.request_device_sync()
        module = self._device.create_shader_module(code=WGSL_GQA_DECODE)
        self._pipeline = self._device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )

    def __call__(self, q, k_cache, v_cache, ctx_len: int) -> np.ndarray:
        n_heads, n_kv, dim, cap = validate(q, k_cache, v_cache, ctx_len)
        dev = self._device
        usage = self._wgpu.BufferUsage
        q_c = np.ascontiguousarray(q)
        bufs = [
            dev.create_buffer_with_data(data=q_c, usage=usage.STORAGE),
            dev.create_buffer_with_data(data=np.ascontiguousarray(k_cache), usage=usage.STORAGE),
            dev.create_buffer_with_data(data=np.ascontiguousarray(v_cache), usage=usage.STORAGE),
            dev.create_buffer(size=q_c.nbytes, usage=usage.STORAGE | usage.COPY_SRC),
            dev.create_buffer_with_data(
                data=np.array([n_heads, n_kv, dim, ctx_len, cap], dtype=np.uint32), usage=usage.STORAGE
            ),
        ]
        entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                   for i, b in enumerate(bufs)]
        bind_group = dev.create_bind_group(layout=self._pipeline.get_bind_group_layout(0), entries=entries)
        encoder = dev.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups((n_heads + WORKGROUP - 1) // WORKGROUP)
        cpass.end()
        dev.queue.submit([encoder.finish()])
        out = np.frombuffer(dev.queue.read_buffer(bufs[3]), dtype=np.float32)
        return out.reshape(n_heads, dim).copy()


def main() -> int:
    kernel = GqaDecodeKernel()
    q = np.array([[1.0, 0.0]], dtype=np.float32)
    k = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)   # KV=1, cap=2, D=2
    v = np.array([[[10.0, 0.0], [0.0, 10.0]]], dtype=np.float32)
    got = kernel(q, k, v, ctx_len=2)
    want = reference(q, k, v, 2).astype(np.float32)
    assert np.allclose(got, want, rtol=1e-5, atol=1e-5), (got, want)
    print("wgsl_gqa_decode self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
