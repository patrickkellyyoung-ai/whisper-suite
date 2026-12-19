"""WGSL fused Q4_K x F32 matvec compute shader and Python launcher (ATLAS3-013-R2).

Computes y = W x, where W is a Q4_K-quantised matrix (rows x cols, row-major in GGUF
block order) and x is an F32 vector. The weights are never expanded to F32 on the
host: each GPU invocation decodes its row's Q4_K blocks in registers and accumulates
the dot product. One invocation owns one output row.

ggml block_q4_K (QK_K = 256, 144 bytes, 36 u32 words):
    bytes 0..1   d     fp16   (read with unpack2x16float on word 0)
    bytes 2..3   dmin  fp16
    bytes 4..15  12 bytes of packed 6-bit scales and mins (get_scale_min_k4)
    bytes 16..143 128 bytes of 4-bit codes; group j uses bytes 16+32j..47+32j, its
                  low nibbles weight sub-block 2j and its high nibbles 2j+1.

Launcher: ``Q4KMatVec().matvec(weight_bytes, rows, cols, x)`` runs on the first
high-performance WebGPU adapter (Vulkan/DX12/Metal). No llama.cpp or server process.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

BLOCK_BYTES = 144
QK_K = 256
WORKGROUP = 64

WGSL_Q4K_MATVEC = """
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;   // [rows, blocks_per_row]

const BLOCK_WORDS: u32 = 36u;

// Byte `i` of the block that starts at word `base`.
fn byte_at(base: u32, i: u32) -> u32 {
    return (weights[base + i / 4u] >> ((i % 4u) * 8u)) & 0xFFu;
}

// Byte `i` of the 12-byte packed scale table (block bytes 4..15).
fn sbyte(base: u32, i: u32) -> u32 {
    return byte_at(base, 4u + i);
}

// ggml get_scale_min_k4: returns (scale, min) for sub-block j in 0..7.
fn scale_min(base: u32, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(sbyte(base, j) & 63u, sbyte(base, j + 4u) & 63u);
    }
    let sc = (sbyte(base, j + 4u) & 0xFu) | ((sbyte(base, j - 4u) >> 6u) << 4u);
    let mn = (sbyte(base, j + 4u) >> 4u) | ((sbyte(base, j) >> 6u) << 4u);
    return vec2<u32>(sc, mn);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let rows = params[0];
    let blocks = params[1];
    if (row >= rows) {
        return;
    }
    var acc: f32 = 0.0;
    for (var bi: u32 = 0u; bi < blocks; bi = bi + 1u) {
        let base = (row * blocks + bi) * BLOCK_WORDS;
        let dd = unpack2x16float(weights[base]);
        let d = dd.x;
        let dmin = dd.y;
        let xbase = bi * 256u;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let s_lo = scale_min(base, 2u * j);
            let s_hi = scale_min(base, 2u * j + 1u);
            let d_lo = d * f32(s_lo.x);
            let m_lo = dmin * f32(s_lo.y);
            let d_hi = d * f32(s_hi.x);
            let m_hi = dmin * f32(s_hi.y);
            let qbase = 16u + 32u * j;
            let xo = xbase + 64u * j;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let q = byte_at(base, qbase + l);
                let lo = f32(q & 0xFu);
                let hi = f32(q >> 4u);
                acc = acc + (d_lo * lo - m_lo) * x[xo + l];
                acc = acc + (d_hi * hi - m_hi) * x[xo + 32u + l];
            }
        }
    }
    y[row] = acc;
}
"""


class MatVecError(ValueError):
    """Raised for shapes, sizes or dtypes the Q4_K kernel cannot take."""


def validate_problem(weight_bytes: bytes, rows: int, cols: int, x: np.ndarray) -> int:
    if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
        raise MatVecError("rows must be a positive integer")
    if not isinstance(cols, int) or isinstance(cols, bool) or cols <= 0:
        raise MatVecError("cols must be a positive integer")
    if cols % QK_K:
        raise MatVecError(f"cols ({cols}) must be a multiple of {QK_K}")
    blocks = cols // QK_K
    expected = rows * blocks * BLOCK_BYTES
    if len(weight_bytes) != expected:
        raise MatVecError(f"weights need {expected} bytes, got {len(weight_bytes)}")
    if x.dtype != np.float32 or x.shape != (cols,):
        raise MatVecError(f"x must be float32 with shape ({cols},)")
    if not np.all(np.isfinite(x)):
        raise MatVecError("x contains non-finite values")
    return blocks


class Q4KMatVec:
    """Runs the Q4_K matvec shader on a WebGPU device."""

    def __init__(self, power_preference: str = "high-performance") -> None:
        try:
            import wgpu  # type: ignore
        except ImportError as exc:
            raise MatVecError("the wgpu package is required to run the GPU kernel") from exc
        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise MatVecError("no WebGPU adapter available")
        self.adapter_name = adapter.info.get("device", "")
        self.backend = adapter.info.get("backend_type", "")
        self._device = adapter.request_device_sync()
        module = self._device.create_shader_module(code=WGSL_Q4K_MATVEC)
        self._pipeline = self._device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )

    def matvec(self, weight_bytes: bytes, rows: int, cols: int, x: np.ndarray) -> np.ndarray:
        blocks = validate_problem(weight_bytes, rows, cols, x)
        dev = self._device
        usage = self._wgpu.BufferUsage
        w_buf = dev.create_buffer_with_data(
            data=np.frombuffer(weight_bytes, dtype=np.uint32).copy(), usage=usage.STORAGE
        )
        x_buf = dev.create_buffer_with_data(data=np.ascontiguousarray(x), usage=usage.STORAGE)
        y_buf = dev.create_buffer(size=rows * 4, usage=usage.STORAGE | usage.COPY_SRC)
        p_buf = dev.create_buffer_with_data(
            data=np.array([rows, blocks], dtype=np.uint32), usage=usage.STORAGE
        )
        layout = self._pipeline.get_bind_group_layout(0)
        entries = []
        for binding, buf in enumerate((w_buf, x_buf, y_buf, p_buf)):
            entries.append({"binding": binding, "resource": {"buffer": buf, "offset": 0, "size": buf.size}})
        bind_group = dev.create_bind_group(layout=layout, entries=entries)

        encoder = dev.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups((rows + WORKGROUP - 1) // WORKGROUP)
        cpass.end()
        dev.queue.submit([encoder.finish()])
        out = np.frombuffer(dev.queue.read_buffer(y_buf), dtype=np.float32)
        return out[:rows].copy()


def main() -> int:
    # Real GPU round trip on a tiny matrix: one block per row, unit scales, codes = 1.
    rows, cols = 3, QK_K
    weight = bytearray(rows * BLOCK_BYTES)
    for r in range(rows):
        base = r * BLOCK_BYTES
        weight[base:base + 4] = np.array([1.0, 0.0], dtype=np.float16).tobytes()  # d=1, dmin=0
        weight[base + 4] = 1                     # scale[0] = 1 for sub-block 0
        weight[base + 16:base + 144] = bytes([0x11]) * 128   # every code = 1
    x = np.ones(cols, dtype=np.float32)
    y = Q4KMatVec().matvec(bytes(weight), rows, cols, x)
    # sub-block 0 (first 32) has code 1 * scale 1 = 1; sub-blocks 1..7 have scale 0 => 0.
    # Each row sums the 32 weights of sub-block 0 and the 32 high nibbles at sub-block 1 (scale 0).
    expected = np.full(rows, 32.0 + 0.0, dtype=np.float32)
    assert np.allclose(y, expected), (y, expected)
    print("wgsl_q4k_matvec self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
