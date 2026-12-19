"""WGSL Q8_0 KV-cache quantize-on-write and dequant-on-read kernels.

The KV cache stores keys and values as Q8_0 blocks: 32 values per block, following ggml:

    amax = max_i |x_i|          d  = amax / 127        (f32, used to quantise)
    q_i  = clamp(round(x_i / d), -127, 127)            (stored as int8 values)
    stored scale = float16(d)                          (one per block)
    dequant: x'_i = q_i * float32(float16(d))

Quantise-on-write runs one 32-thread workgroup per block: a workgroup tree reduction finds
amax, then each thread writes its quant and thread 0 writes the scale. The scale is packed
into a u32 with pack2x16float, so the cache needs no 16-bit storage type.
Dequant-on-read is elementwise: each value is its quant times its block's scale.

Deliverable: whisper_atlas/atlas/native/runtime/kv_q8_kernels.py
"""
from __future__ import annotations

import struct
import sys

import numpy as np

BLOCK = 32
QMAX = 127

QUANTIZE_WGSL = """
struct Params {
    nblocks: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> quants: array<i32>;
@group(0) @binding(2) var<storage, read_write> scales: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> amax_sh: array<f32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg.x;
    let t = lid.x;
    if (b >= params.nblocks) {
        return;
    }
    let idx = b * 32u + t;
    let v = src[idx];
    amax_sh[t] = abs(v);
    workgroupBarrier();
    var stride: u32 = 16u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) {
            amax_sh[t] = max(amax_sh[t], amax_sh[t + stride]);
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let amax = amax_sh[0];
    let d = amax / 127.0;
    var id: f32 = 0.0;
    if (d > 0.0) {
        id = 1.0 / d;
    }
    let q = clamp(round(v * id), -127.0, 127.0);
    quants[idx] = i32(q);
    if (t == 0u) {
        scales[b] = pack2x16float(vec2<f32>(d, 0.0));
    }
}
"""

DEQUANT_WGSL = """
struct Params {
    n: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<storage, read> quants: array<i32>;
@group(0) @binding(1) var<storage, read> scales: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) {
        return;
    }
    let s = unpack2x16float(scales[i / 32u]).x;
    dst[i] = f32(quants[i]) * s;
}
"""


def quantize_reference(x: np.ndarray):
    """CPU reference: returns (quants int32 [n], scales float32 [n/32] as float16-rounded)."""
    flat = np.asarray(x, dtype=np.float32).reshape(-1, BLOCK)
    amax = np.max(np.abs(flat), axis=1)
    d = (amax / np.float32(QMAX)).astype(np.float32)
    with np.errstate(divide="ignore"):
        id_ = np.where(d > 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.round(flat * id_[:, None]), -QMAX, QMAX).astype(np.int32)
    scales16 = d.astype(np.float16).astype(np.float32)
    return q.reshape(-1), scales16


def dequantize_reference(quants: np.ndarray, scales: np.ndarray) -> np.ndarray:
    q = np.asarray(quants, dtype=np.float32).reshape(-1, BLOCK)
    return (q * np.asarray(scales, dtype=np.float32)[:, None]).reshape(-1).astype(np.float32)


class KvQ8:
    """Quantise-on-write and dequant-on-read for a Q8_0 KV cache on a WebGPU adapter."""

    def __init__(self, power_preference: str = "high-performance"):
        import wgpu

        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available")
        self.adapter_info = dict(adapter.info)
        self.device = adapter.request_device_sync()
        self._qpipe = self.device.create_compute_pipeline(
            layout="auto",
            compute={"module": self.device.create_shader_module(code=QUANTIZE_WGSL), "entry_point": "main"},
        )
        self._dpipe = self.device.create_compute_pipeline(
            layout="auto",
            compute={"module": self.device.create_shader_module(code=DEQUANT_WGSL), "entry_point": "main"},
        )

    def _storage(self, data: bytes, *, readback: bool = False):
        wgpu = self._wgpu
        usage = wgpu.BufferUsage.STORAGE | (wgpu.BufferUsage.COPY_SRC if readback else 0)
        return self.device.create_buffer_with_data(data=data, usage=usage)

    def quantize(self, x: np.ndarray):
        wgpu = self._wgpu
        flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        if flat.size == 0 or flat.size % BLOCK:
            raise ValueError("input length must be a positive multiple of 32")
        n = flat.size
        nblocks = n // BLOCK
        src = self._storage(flat.tobytes())
        q_buf = self.device.create_buffer(size=n * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        s_buf = self.device.create_buffer(size=nblocks * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        p_buf = self.device.create_buffer_with_data(data=struct.pack("<4I", nblocks, 0, 0, 0),
                                                    usage=wgpu.BufferUsage.UNIFORM)
        bind = self.device.create_bind_group(
            layout=self._qpipe.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": src, "offset": 0, "size": src.size}},
                {"binding": 1, "resource": {"buffer": q_buf, "offset": 0, "size": n * 4}},
                {"binding": 2, "resource": {"buffer": s_buf, "offset": 0, "size": nblocks * 4}},
                {"binding": 3, "resource": {"buffer": p_buf, "offset": 0, "size": p_buf.size}},
            ],
        )
        enc = self.device.create_command_encoder()
        cpass = enc.begin_compute_pass()
        cpass.set_pipeline(self._qpipe)
        cpass.set_bind_group(0, bind)
        cpass.dispatch_workgroups(nblocks, 1, 1)
        cpass.end()
        self.device.queue.submit([enc.finish()])
        quants = np.frombuffer(bytes(self.device.queue.read_buffer(q_buf)), dtype=np.int32).copy()
        packed = np.frombuffer(bytes(self.device.queue.read_buffer(s_buf)), dtype=np.uint32).copy()
        scales = (packed & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
        return quants, scales

    def dequantize(self, quants: np.ndarray, scales: np.ndarray) -> np.ndarray:
        wgpu = self._wgpu
        q = np.ascontiguousarray(quants, dtype=np.int32).reshape(-1)
        n = q.size
        if n == 0 or n % BLOCK:
            raise ValueError("quant length must be a positive multiple of 32")
        s = np.ascontiguousarray(scales, dtype=np.float32).reshape(-1)
        if s.size != n // BLOCK:
            raise ValueError("one scale per 32 quants is required")
        packed = np.array([int(np.float16(v).view(np.uint16)) for v in s], dtype=np.uint32)
        q_buf = self._storage(q.tobytes())
        s_buf = self._storage(packed.tobytes())
        out_buf = self.device.create_buffer(size=n * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        p_buf = self.device.create_buffer_with_data(data=struct.pack("<4I", n, 0, 0, 0),
                                                    usage=wgpu.BufferUsage.UNIFORM)
        bind = self.device.create_bind_group(
            layout=self._dpipe.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": q_buf, "offset": 0, "size": q_buf.size}},
                {"binding": 1, "resource": {"buffer": s_buf, "offset": 0, "size": s_buf.size}},
                {"binding": 2, "resource": {"buffer": out_buf, "offset": 0, "size": n * 4}},
                {"binding": 3, "resource": {"buffer": p_buf, "offset": 0, "size": p_buf.size}},
            ],
        )
        enc = self.device.create_command_encoder()
        cpass = enc.begin_compute_pass()
        cpass.set_pipeline(self._dpipe)
        cpass.set_bind_group(0, bind)
        cpass.dispatch_workgroups((n + 63) // 64, 1, 1)
        cpass.end()
        self.device.queue.submit([enc.finish()])
        return np.frombuffer(bytes(self.device.queue.read_buffer(out_buf)), dtype=np.float32).copy()


def main() -> int:
    """Self-check: write a KV slab, read it back, compare against the CPU reference."""
    rng = np.random.default_rng(0)
    kv = (rng.standard_normal((16, 128)) * 2.0).astype(np.float32).reshape(-1)
    kern = KvQ8()
    q, s = kern.quantize(kv)
    deq = kern.dequantize(q, s)
    q_ref, s_ref = quantize_reference(kv)
    assert np.array_equal(q, q_ref), "quants differ from reference"
    assert np.allclose(s, s_ref, rtol=0, atol=0), "scales differ from reference"
    assert np.allclose(deq, dequantize_reference(q, s), atol=1e-6)
    print("KV_Q8_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
