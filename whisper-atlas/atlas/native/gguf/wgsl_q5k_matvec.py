"""WGSL fused Q5_K x F32 matrix-vector kernel and launcher (ATLAS3-014-R2).

y = W x, where W is stored as Q5_K blocks (176 bytes per 256 weights, row-major:
each row has n_cols / 256 consecutive blocks). The kernel dequantises inside the
dot product, so the full f32 matrix is never materialised.

Q5_K block layout (ggml):
    d      fp16   super-block scale          bytes 0..1
    dmin   fp16   super-block minimum        bytes 2..3
    scales 12 B   six-bit scale/min pairs    bytes 4..15
    qh     32 B   fifth bit of each weight   bytes 16..47
    qs     128 B  low 4 bits of each weight  bytes 48..175

Dequantisation per weight, following ggml dequantize_row_q5_K:
    value = d_sub * (nibble + (qh bit ? 16 : 0)) - m_sub

launch_matvec() runs the WGSL shader on a real adapter with wgpu. The CPU
reference matvec_ref() implements the same arithmetic, and the tests compare the
two. No llama.cpp or llama-server is used.
"""

from __future__ import annotations

import math
import struct
import sys
from typing import List, Sequence

QK_K = 256
BLOCK_BYTES = 176
WORKGROUP = 64

ERR_SHAPE = "bad_shape"
ERR_NO_ADAPTER = "no_gpu_adapter"


class Q5KKernelError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _scale_min(j: int, sc: bytes):
    if j < 4:
        return sc[j] & 63, sc[j + 4] & 63
    d = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)
    m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
    return d, m


def dequant_block(block: bytes) -> List[float]:
    """CPU dequantisation of one 176-byte Q5_K block, matching the kernel's arithmetic."""
    if len(block) != BLOCK_BYTES:
        raise Q5KKernelError(ERR_SHAPE, f"a Q5_K block is {BLOCK_BYTES} bytes")
    d, dmin = struct.unpack("<ee", block[0:4])
    sc = block[4:16]
    qh = block[16:48]
    qs = block[48:176]
    out = [0.0] * QK_K
    is_ = 0
    u1, u2 = 1, 2
    for j in range(0, QK_K, 64):
        s1, m1 = _scale_min(is_, sc)
        s2, m2 = _scale_min(is_ + 1, sc)
        d1, mm1 = d * s1, dmin * m1
        d2, mm2 = d * s2, dmin * m2
        for l in range(32):
            ql = qs[(j // 2) + l]
            lo = (ql & 0x0F) + (16 if qh[l] & u1 else 0)
            hi = (ql >> 4) + (16 if qh[l] & u2 else 0)
            out[j + l] = d1 * lo - mm1
            out[j + 32 + l] = d2 * hi - mm2
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return out


def matvec_ref(weights: bytes, n_rows: int, n_cols: int, x: Sequence[float]) -> List[float]:
    """CPU reference for y = W x with W stored as Q5_K blocks."""
    _check_shape(weights, n_rows, n_cols, x)
    n_blocks = n_cols // QK_K
    y = []
    for r in range(n_rows):
        acc = 0.0
        for b in range(n_blocks):
            off = (r * n_blocks + b) * BLOCK_BYTES
            w = dequant_block(weights[off:off + BLOCK_BYTES])
            xb = x[b * QK_K:(b + 1) * QK_K]
            acc += sum(wi * xi for wi, xi in zip(w, xb))
        y.append(acc)
    return y


def _check_shape(weights: bytes, n_rows: int, n_cols: int, x: Sequence[float]) -> None:
    if n_rows <= 0 or n_cols <= 0:
        raise Q5KKernelError(ERR_SHAPE, "rows and cols must be positive")
    if n_cols % QK_K:
        raise Q5KKernelError(ERR_SHAPE, f"cols {n_cols} is not a multiple of {QK_K}")
    if len(x) != n_cols:
        raise Q5KKernelError(ERR_SHAPE, f"x has {len(x)} entries, expected {n_cols}")
    expected = n_rows * (n_cols // QK_K) * BLOCK_BYTES
    if len(weights) != expected:
        raise Q5KKernelError(ERR_SHAPE, f"weights are {len(weights)} bytes, expected {expected}")


def wgsl_source() -> str:
    """The compute shader. Byte access goes through u32 words, since WGSL has no u8 storage."""
    return f"""
struct Params {{
    n_rows: u32,
    n_blocks: u32,
    pad0: u32,
    pad1: u32,
}};

@group(0) @binding(0) var<storage, read> wbytes: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

fn byte_at(off: u32) -> u32 {{
    return (wbytes[off >> 2u] >> ((off & 3u) * 8u)) & 0xFFu;
}}

fn scale_min(j: u32, sbase: u32) -> vec2<u32> {{
    if (j < 4u) {{
        return vec2<u32>(byte_at(sbase + j) & 63u, byte_at(sbase + j + 4u) & 63u);
    }}
    let d = (byte_at(sbase + j + 4u) & 0xFu) | ((byte_at(sbase + j - 4u) >> 6u) << 4u);
    let m = (byte_at(sbase + j + 4u) >> 4u) | ((byte_at(sbase + j) >> 6u) << 4u);
    return vec2<u32>(d, m);
}}

@compute @workgroup_size({WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let row = gid.x;
    if (row >= p.n_rows) {{
        return;
    }}
    var acc: f32 = 0.0;
    for (var b: u32 = 0u; b < p.n_blocks; b = b + 1u) {{
        let blk = (row * p.n_blocks + b) * {BLOCK_BYTES}u;
        // d and dmin are the first two fp16 values, at the block's first word.
        let dd = unpack2x16float(wbytes[blk >> 2u]);
        let d = dd.x;
        let dmin = dd.y;
        let sbase = blk + 4u;
        let qhbase = blk + 16u;
        let qsbase = blk + 48u;
        let xbase = b * 256u;
        var is_: u32 = 0u;
        var u1: u32 = 1u;
        var u2: u32 = 2u;
        for (var j: u32 = 0u; j < 256u; j = j + 64u) {{
            let s1 = scale_min(is_, sbase);
            let s2 = scale_min(is_ + 1u, sbase);
            let d1 = d * f32(s1.x);
            let m1 = dmin * f32(s1.y);
            let d2 = d * f32(s2.x);
            let m2 = dmin * f32(s2.y);
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {{
                let qlb = byte_at(qsbase + (j / 2u) + l);
                let qhb = byte_at(qhbase + l);
                var lo: u32 = qlb & 0xFu;
                if ((qhb & u1) != 0u) {{ lo = lo + 16u; }}
                var hi: u32 = qlb >> 4u;
                if ((qhb & u2) != 0u) {{ hi = hi + 16u; }}
                acc = acc + (d1 * f32(lo) - m1) * x[xbase + j + l];
                acc = acc + (d2 * f32(hi) - m2) * x[xbase + j + 32u + l];
            }}
            is_ = is_ + 2u;
            u1 = u1 << 2u;
            u2 = u2 << 2u;
        }}
    }}
    y[row] = acc;
}}
"""


def _pad4(data: bytes) -> bytes:
    return data + b"\x00" * ((-len(data)) % 4)


def launch_matvec(weights: bytes, n_rows: int, n_cols: int, x: Sequence[float]) -> List[float]:
    """Run the WGSL kernel on the first available GPU adapter and return y."""
    _check_shape(weights, n_rows, n_cols, x)
    import numpy as np
    import wgpu

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise Q5KKernelError(ERR_NO_ADAPTER, "no WebGPU adapter is available")
    device = adapter.request_device_sync()
    usage = wgpu.BufferUsage

    w_buf = device.create_buffer_with_data(data=_pad4(weights), usage=usage.STORAGE)
    x_arr = np.asarray(x, dtype=np.float32)
    x_buf = device.create_buffer_with_data(data=x_arr.tobytes(), usage=usage.STORAGE)
    y_size = max(4, n_rows * 4)
    y_buf = device.create_buffer(size=y_size, usage=usage.STORAGE | usage.COPY_SRC)
    params = struct.pack("<IIII", n_rows, n_cols // QK_K, 0, 0)
    p_buf = device.create_buffer_with_data(data=params, usage=usage.UNIFORM)

    module = device.create_shader_module(code=wgsl_source())
    pipeline = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
    layout = pipeline.get_bind_group_layout(0)
    bind = device.create_bind_group(layout=layout, entries=[
        {"binding": 0, "resource": {"buffer": w_buf, "offset": 0, "size": w_buf.size}},
        {"binding": 1, "resource": {"buffer": x_buf, "offset": 0, "size": x_buf.size}},
        {"binding": 2, "resource": {"buffer": y_buf, "offset": 0, "size": y_buf.size}},
        {"binding": 3, "resource": {"buffer": p_buf, "offset": 0, "size": p_buf.size}},
    ])

    encoder = device.create_command_encoder()
    cpass = encoder.begin_compute_pass()
    cpass.set_pipeline(pipeline)
    cpass.set_bind_group(0, bind)
    cpass.dispatch_workgroups(math.ceil(n_rows / WORKGROUP))
    cpass.end()
    device.queue.submit([encoder.finish()])

    raw = device.queue.read_buffer(y_buf, 0, n_rows * 4)
    return np.frombuffer(bytes(raw), dtype=np.float32)[:n_rows].tolist()


def main() -> int:
    """Run the ATLAS3-014-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parents[3] / "tests" / "test_atlas3_014_wgsl_q5k.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("ATLAS3-014-R2 PASS: WGSL fused Q5_K matvec verified on GPU")
    return 0


if __name__ == "__main__":
    sys.exit(main())
