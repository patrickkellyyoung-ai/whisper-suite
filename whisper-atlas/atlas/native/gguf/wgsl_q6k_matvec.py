"""WGSL fused Q6_K x F32 MatVec compute shader and Python launcher.

Computes y[r] = sum_k dequant(W[r, k]) * x[k] where W is a row-major matrix of GGUF
Q6_K super-blocks (256 weights, 210 bytes each):

    bytes   0..128  ql      low 4 bits of each 6-bit quant
    bytes 128..192  qh      high 2 bits (four 2-bit fields per byte)
    bytes 192..208  scales  16 signed int8 sub-block scales
    bytes 208..210  d       fp16 super-block scale

Dequantisation follows ggml's dequantize_row_q6_K: each 128-weight half uses ql
and qh offset by 64 and 32 bytes, with scales offset by 8. The shader performs the
dequantisation and the dot product in one pass: one workgroup per output row, 64
threads striding over blocks, then a workgroup tree reduction. The launcher runs
the shader on a WebGPU adapter through wgpu-py.

Deliverable: whisper_atlas/atlas/native/gguf/wgsl_q6k_matvec.py
"""
from __future__ import annotations

import struct
import sys

import numpy as np

BLOCK_WEIGHTS = 256
BLOCK_BYTES = 210
WORKGROUP = 64

WGSL_SOURCE = """
struct Params {
    rows: u32,
    blocks_per_row: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> partial: array<f32, 64>;

fn byte_at(i: u32) -> u32 {
    return (weights[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

fn signed_byte_at(i: u32) -> i32 {
    return bitcast<i32>(byte_at(i) << 24u) >> 24u;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let tid = lid.x;
    var acc: f32 = 0.0;
    if (row < params.rows) {
        for (var b: u32 = tid; b < params.blocks_per_row; b = b + 64u) {
            let base = (row * params.blocks_per_row + b) * 210u;
            let d = unpack2x16float(byte_at(base + 208u) | (byte_at(base + 209u) << 8u)).x;
            for (var half: u32 = 0u; half < 2u; half = half + 1u) {
                let ql_off = base + 64u * half;
                let qh_off = base + 128u + 32u * half;
                let sc_off = base + 192u + 8u * half;
                let xo = b * 256u + 128u * half;
                for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                    let is = l / 16u;
                    let qh = byte_at(qh_off + l);
                    let ql0 = byte_at(ql_off + l);
                    let ql32 = byte_at(ql_off + l + 32u);
                    let q1 = f32(i32((ql0 & 0xfu) | ((qh & 3u) << 4u)) - 32);
                    let q2 = f32(i32((ql32 & 0xfu) | (((qh >> 2u) & 3u) << 4u)) - 32);
                    let q3 = f32(i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
                    let q4 = f32(i32((ql32 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);
                    let s0 = f32(signed_byte_at(sc_off + is));
                    let s2 = f32(signed_byte_at(sc_off + is + 2u));
                    let s4 = f32(signed_byte_at(sc_off + is + 4u));
                    let s6 = f32(signed_byte_at(sc_off + is + 6u));
                    acc = acc + d * s0 * q1 * x[xo + l];
                    acc = acc + d * s2 * q2 * x[xo + l + 32u];
                    acc = acc + d * s4 * q3 * x[xo + l + 64u];
                    acc = acc + d * s6 * q4 * x[xo + l + 96u];
                }
            }
        }
    }
    partial[tid] = acc;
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
    if (tid == 0u && row < params.rows) {
        y[row] = partial[0];
    }
}
"""


def dequant_q6k_blocks(raw: bytes, n_blocks: int) -> np.ndarray:
    """CPU reference: dequantise Q6_K blocks to float32 (ggml dequantize_row_q6_K)."""
    if n_blocks < 0 or len(raw) < n_blocks * BLOCK_BYTES:
        raise ValueError("buffer too small for requested Q6_K blocks")
    out = np.zeros(n_blocks * BLOCK_WEIGHTS, dtype=np.float32)
    for b in range(n_blocks):
        blk = raw[b * BLOCK_BYTES:(b + 1) * BLOCK_BYTES]
        ql = np.frombuffer(blk, dtype=np.uint8, count=128, offset=0).astype(np.int32)
        qh = np.frombuffer(blk, dtype=np.uint8, count=64, offset=128).astype(np.int32)
        sc = np.frombuffer(blk, dtype=np.int8, count=16, offset=192).astype(np.float32)
        d = np.float32(np.frombuffer(blk, dtype="<f2", count=1, offset=208)[0])
        for half in range(2):
            qlh = ql[64 * half:64 * half + 64]
            qhh = qh[32 * half:32 * half + 32]
            sch = sc[8 * half:8 * half + 8]
            for l in range(32):
                is_ = l // 16
                q1 = ((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32
                q2 = ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32
                q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32
                q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32
                base = b * BLOCK_WEIGHTS + 128 * half
                out[base + l] = d * sch[is_ + 0] * q1
                out[base + l + 32] = d * sch[is_ + 2] * q2
                out[base + l + 64] = d * sch[is_ + 4] * q3
                out[base + l + 96] = d * sch[is_ + 6] * q4
    return out


def matvec_reference(raw: bytes, rows: int, blocks_per_row: int, x: np.ndarray) -> np.ndarray:
    """CPU reference for y = W x with W stored as Q6_K rows."""
    w = dequant_q6k_blocks(raw, rows * blocks_per_row).reshape(rows, blocks_per_row * BLOCK_WEIGHTS)
    return (w @ x.astype(np.float32)).astype(np.float32)


class Q6KMatVec:
    """Runs the WGSL kernel on a WebGPU adapter."""

    def __init__(self, power_preference: str = "high-performance"):
        import wgpu

        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise RuntimeError("no WebGPU adapter available")
        self.adapter_info = dict(adapter.info)
        self.device = adapter.request_device_sync()
        self._module = self.device.create_shader_module(code=WGSL_SOURCE)
        self._pipeline = self.device.create_compute_pipeline(
            layout="auto",
            compute={"module": self._module, "entry_point": "main"},
        )

    def matvec(self, raw: bytes, rows: int, blocks_per_row: int, x: np.ndarray) -> np.ndarray:
        wgpu = self._wgpu
        if rows <= 0 or blocks_per_row <= 0:
            raise ValueError("rows and blocks_per_row must be positive")
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.shape[0] != blocks_per_row * BLOCK_WEIGHTS:
            raise ValueError("x length must equal blocks_per_row * 256")
        need = rows * blocks_per_row * BLOCK_BYTES
        if len(raw) < need:
            raise ValueError("weight buffer too small")
        padded = raw[:need] + b"\x00" * ((-need) % 4)
        w_buf = self.device.create_buffer_with_data(data=padded, usage=wgpu.BufferUsage.STORAGE)
        x_buf = self.device.create_buffer_with_data(data=x.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        y_size = rows * 4
        y_buf = self.device.create_buffer(
            size=y_size,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
        )
        params = struct.pack("<4I", rows, blocks_per_row, 0, 0)
        p_buf = self.device.create_buffer_with_data(data=params, usage=wgpu.BufferUsage.UNIFORM)
        layout = self._pipeline.get_bind_group_layout(0)
        bind = self.device.create_bind_group(
            layout=layout,
            entries=[
                {"binding": 0, "resource": {"buffer": w_buf, "offset": 0, "size": w_buf.size}},
                {"binding": 1, "resource": {"buffer": x_buf, "offset": 0, "size": x_buf.size}},
                {"binding": 2, "resource": {"buffer": y_buf, "offset": 0, "size": y_size}},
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
        return np.frombuffer(bytes(data), dtype=np.float32).copy()


def main() -> int:
    """Self-check: tiny matrix on the GPU against the CPU reference."""
    rng = np.random.default_rng(0)
    raw = _random_q6k(2, rng)
    x = rng.standard_normal(256).astype(np.float32)
    ref = matvec_reference(raw, 2, 1, x)
    gpu = Q6KMatVec().matvec(raw, 2, 1, x)
    assert np.allclose(gpu, ref, rtol=1e-3, atol=1e-3), (gpu, ref)
    print("WGSL_Q6K_MATVEC_SELFTEST: PASS")
    return 0


def _random_q6k(n_blocks: int, rng: np.random.Generator) -> bytes:
    """Encode random Q6_K blocks (test helper)."""
    out = bytearray()
    for _ in range(n_blocks):
        q6 = rng.integers(0, 64, size=256)  # 6-bit values
        scales = rng.integers(-20, 21, size=16).astype(np.int8)
        d = np.float16(rng.uniform(0.01, 0.1))
        ql = np.zeros(128, dtype=np.uint8)
        qh = np.zeros(64, dtype=np.uint8)
        for half in range(2):
            for l in range(32):
                v = [int(q6[128 * half + l + k * 32]) for k in range(4)]
                ql[64 * half + l] = (v[0] & 0xF) | ((v[2] & 0xF) << 4)
                ql[64 * half + l + 32] = (v[1] & 0xF) | ((v[3] & 0xF) << 4)
                qh[32 * half + l] = (
                    ((v[0] >> 4) & 3)
                    | (((v[1] >> 4) & 3) << 2)
                    | (((v[2] >> 4) & 3) << 4)
                    | (((v[3] >> 4) & 3) << 6)
                )
        out += ql.tobytes() + qh.tobytes() + scales.tobytes() + d.tobytes()
    return bytes(out)


if __name__ == "__main__":
    sys.exit(main())
