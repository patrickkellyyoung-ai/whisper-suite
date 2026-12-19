"""Per-head Q/K RMSNorm kernel (Qwen3 / Gemma3 style) with WGSL shader and launcher.

Qwen3 and Gemma3 normalise the query and key vectors of each attention head before the
rotary embedding and dot product:

    y[r, d] = x[r, d] / sqrt( mean_d(x[r, :]^2) + eps ) * w[d]

where r indexes (token, head) rows and w is a learned weight of length head_dim shared by
all heads. The normalisation is over the head dimension only, never across heads.

The shader runs one workgroup per row: 64 threads each sum a strided slice of x^2, a
workgroup tree reduction produces the sum, and every thread then writes its slice scaled
by the inverse root-mean-square.

Deliverable: whisper_atlas/atlas/native/runtime/qk_norm.py
"""
from __future__ import annotations

import struct
import sys

import numpy as np

WORKGROUP = 64
DEFAULT_EPS = 1e-6

WGSL_SOURCE = """
struct Params {
    rows: u32,
    head_dim: u32,
    eps: f32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let tid = lid.x;
    if (row >= params.rows) {
        return;
    }
    let base = row * params.head_dim;

    var ss: f32 = 0.0;
    for (var d: u32 = tid; d < params.head_dim; d = d + 64u) {
        let v = x[base + d];
        ss = ss + v * v;
    }
    partial[tid] = ss;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            partial[tid] = partial[tid] + partial[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = inverseSqrt(partial[0] / f32(params.head_dim) + params.eps);

    for (var d: u32 = tid; d < params.head_dim; d = d + 64u) {
        y[base + d] = x[base + d] * inv * w[d];
    }
}
"""


def qk_norm_reference(x: np.ndarray, weight: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """CPU reference. x: [..., head_dim] (each row normalised independently), weight: [head_dim]."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    if w.shape != (x.shape[-1],):
        raise ValueError("weight must have length head_dim")
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps).astype(np.float32) * w).astype(np.float32)


class QkNorm:
    """Runs the per-head RMSNorm on a WebGPU adapter."""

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

    def apply(self, x: np.ndarray, weight: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
        wgpu = self._wgpu
        x = np.ascontiguousarray(x, dtype=np.float32)
        w = np.ascontiguousarray(weight, dtype=np.float32)
        if x.ndim < 1 or x.shape[-1] == 0:
            raise ValueError("x must have a non-empty head dimension")
        head_dim = x.shape[-1]
        if w.shape != (head_dim,):
            raise ValueError("weight must have length head_dim")
        if eps <= 0:
            raise ValueError("eps must be positive")
        rows = x.size // head_dim
        flat = x.reshape(-1)
        size = flat.size * 4
        x_buf = self.device.create_buffer_with_data(data=flat.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        w_buf = self.device.create_buffer_with_data(data=w.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        y_buf = self.device.create_buffer(size=size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        p_buf = self.device.create_buffer_with_data(
            data=struct.pack("<IIfI", rows, head_dim, float(eps), 0), usage=wgpu.BufferUsage.UNIFORM
        )
        bind = self.device.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": x_buf, "offset": 0, "size": size}},
                {"binding": 1, "resource": {"buffer": w_buf, "offset": 0, "size": w_buf.size}},
                {"binding": 2, "resource": {"buffer": y_buf, "offset": 0, "size": size}},
                {"binding": 3, "resource": {"buffer": p_buf, "offset": 0, "size": p_buf.size}},
            ],
        )
        enc = self.device.create_command_encoder()
        cpass = enc.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind)
        cpass.dispatch_workgroups(rows, 1, 1)
        cpass.end()
        self.device.queue.submit([enc.finish()])
        data = self.device.queue.read_buffer(y_buf)
        return np.frombuffer(bytes(data), dtype=np.float32).reshape(x.shape).copy()


def main() -> int:
    """Self-check: Qwen3-sized head (128) over 8 tokens x 4 heads."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 4, 128)).astype(np.float32) * 3.0
    w = rng.uniform(0.5, 1.5, size=128).astype(np.float32)
    got = QkNorm().apply(x, w)
    ref = qk_norm_reference(x, w)
    assert got.shape == x.shape
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-4), float(np.abs(got - ref).max())
    print("QK_NORM_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
