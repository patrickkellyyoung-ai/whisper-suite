"""WGSL tiled F16 x F16 prefill GEMM compute shader and Python launcher.

Computes C = A @ B for row-major matrices A (M x K) and B (K x N) stored as IEEE
binary16, producing float32 C (M x N). This is the prefill-path GEMM: many prompt
tokens are multiplied against a weight matrix at once.

WGSL's `f16` type needs an optional extension that not every adapter exposes, so
the halves are stored packed two per u32 word and unpacked with unpack2x16float,
which is core WGSL. Each 16x16 workgroup stages a 16x16 tile of A and of B in
workgroup memory per step over K, so every element is read from global memory
once per tile instead of once per output.

Deliverable: whisper_atlas/atlas/native/gguf/wgsl_fp16_gemm.py
"""
from __future__ import annotations

import struct
import sys

import numpy as np

TILE = 16

WGSL_SOURCE = """
struct Params {
    m: u32,
    n: u32,
    k: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> a_packed: array<u32>;
@group(0) @binding(1) var<storage, read> b_packed: array<u32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> tile_a: array<array<f32, 16>, 16>;
var<workgroup> tile_b: array<array<f32, 16>, 16>;

fn load_a(idx: u32) -> f32 {
    let v = unpack2x16float(a_packed[idx >> 1u]);
    return select(v.x, v.y, (idx & 1u) == 1u);
}

fn load_b(idx: u32) -> f32 {
    let v = unpack2x16float(b_packed[idx >> 1u]);
    return select(v.x, v.y, (idx & 1u) == 1u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    let ly = lid.y;
    let lx = lid.x;
    var acc: f32 = 0.0;
    let tiles = (params.k + 15u) / 16u;
    for (var t: u32 = 0u; t < tiles; t = t + 1u) {
        let a_col = t * 16u + lx;
        let b_row = t * 16u + ly;
        var av: f32 = 0.0;
        if (row < params.m && a_col < params.k) {
            av = load_a(row * params.k + a_col);
        }
        var bv: f32 = 0.0;
        if (b_row < params.k && col < params.n) {
            bv = load_b(b_row * params.n + col);
        }
        tile_a[ly][lx] = av;
        tile_b[ly][lx] = bv;
        workgroupBarrier();
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = acc + tile_a[ly][i] * tile_b[i][lx];
        }
        workgroupBarrier();
    }
    if (row < params.m && col < params.n) {
        c[row * params.n + col] = acc;
    }
}
"""


def pack_f16(arr: np.ndarray) -> bytes:
    """Pack a float16 array into u32 words (two halves per word), padded to even count."""
    flat = np.ascontiguousarray(arr, dtype="<f2").reshape(-1)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, dtype="<f2")])
    return flat.tobytes()


def gemm_reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CPU reference: float32 accumulation of float16 inputs."""
    return (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float32)


class F16Gemm:
    """Runs the tiled WGSL GEMM on a WebGPU adapter."""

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

    def matmul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        wgpu = self._wgpu
        a = np.asarray(a)
        b = np.asarray(b)
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("A and B must be 2-D")
        m, k = a.shape
        k2, n = b.shape
        if k != k2:
            raise ValueError(f"inner dimensions differ: {k} vs {k2}")
        if m == 0 or n == 0 or k == 0:
            raise ValueError("matrix dimensions must be positive")
        a_buf = self.device.create_buffer_with_data(data=pack_f16(a), usage=wgpu.BufferUsage.STORAGE)
        b_buf = self.device.create_buffer_with_data(data=pack_f16(b), usage=wgpu.BufferUsage.STORAGE)
        c_size = m * n * 4
        c_buf = self.device.create_buffer(
            size=c_size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )
        p_buf = self.device.create_buffer_with_data(
            data=struct.pack("<4I", m, n, k, 0), usage=wgpu.BufferUsage.UNIFORM
        )
        bind = self.device.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": a_buf, "offset": 0, "size": a_buf.size}},
                {"binding": 1, "resource": {"buffer": b_buf, "offset": 0, "size": b_buf.size}},
                {"binding": 2, "resource": {"buffer": c_buf, "offset": 0, "size": c_size}},
                {"binding": 3, "resource": {"buffer": p_buf, "offset": 0, "size": p_buf.size}},
            ],
        )
        enc = self.device.create_command_encoder()
        cpass = enc.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind)
        cpass.dispatch_workgroups((n + TILE - 1) // TILE, (m + TILE - 1) // TILE, 1)
        cpass.end()
        self.device.queue.submit([enc.finish()])
        data = self.device.queue.read_buffer(c_buf)
        return np.frombuffer(bytes(data), dtype=np.float32).reshape(m, n).copy()


def main() -> int:
    """Self-check: a non-tile-aligned product against the CPU reference."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((37, 50)).astype(np.float16)
    b = rng.standard_normal((50, 23)).astype(np.float16)
    got = F16Gemm().matmul(a, b)
    ref = gemm_reference(a, b)
    assert got.shape == (37, 23)
    assert np.allclose(got, ref, rtol=1e-3, atol=1e-3)
    print("WGSL_FP16_GEMM_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
