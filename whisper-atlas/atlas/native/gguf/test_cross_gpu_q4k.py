"""Cross-GPU numerical parity suite for Q4_K MatVec.

The same Q4_K matrix-vector kernel (one workgroup per row, 64 threads striding over
144-byte super-blocks, workgroup tree reduction) is compiled and run on every distinct
Vulkan adapter this host exposes (on this machine: NVIDIA GeForce RTX 3050 and Intel
integrated graphics). Each device's output is checked against the CPU reference in
q4k_unpack.py and against the other devices, so a driver or precision difference between
GPUs shows up as a failing test. Adapters that are absent are skipped, not simulated.

Run `python -I test_cross_gpu_q4k.py` to execute the suite.

Deliverable: whisper_atlas/atlas/native/gguf/test_cross_gpu_q4k.py
"""
from __future__ import annotations

import os
import struct
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import q4k_unpack as Q  # noqa: E402

WGSL = """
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

// ggml get_scale_min_k4: scale and min for sub-block j from the 12 packed bytes at base+4.
fn scale_min(base: u32, j: u32) -> vec2<u32> {
    let s = base + 4u;
    if (j < 4u) {
        return vec2<u32>(byte_at(s + j) & 63u, byte_at(s + j + 4u) & 63u);
    }
    let sc = (byte_at(s + j + 4u) & 0xfu) | ((byte_at(s + j - 4u) >> 6u) << 4u);
    let mn = (byte_at(s + j + 4u) >> 4u) | ((byte_at(s + j) >> 6u) << 4u);
    return vec2<u32>(sc, mn);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
    let tid = lid.x;
    var acc: f32 = 0.0;
    if (row < params.rows) {
        for (var b: u32 = tid; b < params.blocks_per_row; b = b + 64u) {
            let base = (row * params.blocks_per_row + b) * 144u;
            let d = unpack2x16float(byte_at(base) | (byte_at(base + 1u) << 8u)).x;
            let dmin = unpack2x16float(byte_at(base + 2u) | (byte_at(base + 3u) << 8u)).x;
            for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                let sl = scale_min(base, 2u * g);
                let sh = scale_min(base, 2u * g + 1u);
                let dl = d * f32(sl.x);
                let ml = dmin * f32(sl.y);
                let dh = d * f32(sh.x);
                let mh = dmin * f32(sh.y);
                for (var i: u32 = 0u; i < 32u; i = i + 1u) {
                    let qb = byte_at(base + 16u + 32u * g + i);
                    let lo = f32(qb & 0xfu);
                    let hi = f32(qb >> 4u);
                    let xo = b * 256u + 64u * g;
                    acc = acc + (dl * lo - ml) * x[xo + i];
                    acc = acc + (dh * hi - mh) * x[xo + 32u + i];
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


def cpu_matvec(raw: bytes, rows: int, blocks_per_row: int, x: np.ndarray) -> np.ndarray:
    w = Q.unpack_q4k(raw, rows * blocks_per_row).reshape(rows, blocks_per_row * 256)
    return (w @ x.astype(np.float32)).astype(np.float32)


class GpuRunner:
    """Compiles the Q4_K kernel for one wgpu adapter and runs it."""

    def __init__(self, adapter):
        import wgpu

        self._wgpu = wgpu
        self.info = dict(adapter.info)
        self.device = adapter.request_device_sync()
        module = self.device.create_shader_module(code=WGSL)
        self._pipeline = self.device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )

    @property
    def label(self) -> str:
        return f"{self.info.get('device')} [{self.info.get('backend_type')}]"

    def matvec(self, raw: bytes, rows: int, blocks_per_row: int, x: np.ndarray) -> np.ndarray:
        wgpu = self._wgpu
        need = rows * blocks_per_row * Q.BLOCK_BYTES
        padded = raw[:need] + b"\x00" * ((-need) % 4)
        w_buf = self.device.create_buffer_with_data(data=padded, usage=wgpu.BufferUsage.STORAGE)
        x_buf = self.device.create_buffer_with_data(
            data=np.ascontiguousarray(x, dtype=np.float32).tobytes(), usage=wgpu.BufferUsage.STORAGE
        )
        y_size = rows * 4
        y_buf = self.device.create_buffer(
            size=y_size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )
        p_buf = self.device.create_buffer_with_data(
            data=struct.pack("<4I", rows, blocks_per_row, 0, 0), usage=wgpu.BufferUsage.UNIFORM
        )
        bind = self.device.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0),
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
        return np.frombuffer(bytes(self.device.queue.read_buffer(y_buf)), dtype=np.float32).copy()


def vulkan_adapters() -> list:
    """Distinct Vulkan adapters by name (the same GPU is often listed under several backends)."""
    import wgpu

    seen, out = set(), []
    for adapter in wgpu.gpu.enumerate_adapters_sync():
        info = adapter.info
        if info.get("backend_type") != "Vulkan":
            continue
        name = info.get("device")
        if name in seen:
            continue
        seen.add(name)
        out.append(adapter)
    return out


def random_q4k(n_blocks: int, rng: np.random.Generator) -> bytes:
    out = bytearray()
    for _ in range(n_blocks):
        sc = rng.integers(0, 64, size=8)
        mn = rng.integers(0, 64, size=8)
        nib = rng.integers(0, 16, size=256)
        d = float(np.float16(rng.uniform(0.005, 0.05)))
        dmin = float(np.float16(rng.uniform(0.0, 0.05)))
        out += Q._pack_block(d, dmin, sc, mn, nib)
    return bytes(out)


class CrossGpuParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            adapters = vulkan_adapters()
        except Exception as exc:  # noqa: BLE001 - wgpu/driver not usable on this host
            raise unittest.SkipTest(f"WebGPU unavailable: {exc}")
        if not adapters:
            raise unittest.SkipTest("no Vulkan adapter available")
        cls.runners = [GpuRunner(a) for a in adapters]

    def test_every_device_matches_cpu_reference(self):
        rng = np.random.default_rng(100)
        rows, bpr = 6, 2
        raw = random_q4k(rows * bpr, rng)
        x = rng.standard_normal(bpr * 256).astype(np.float32)
        ref = cpu_matvec(raw, rows, bpr, x)
        for r in self.runners:
            with self.subTest(device=r.label):
                got = r.matvec(raw, rows, bpr, x)
                self.assertTrue(np.allclose(got, ref, rtol=1e-3, atol=1e-3), (got, ref))

    def test_devices_agree_with_each_other(self):
        if len(self.runners) < 2:
            self.skipTest("only one Vulkan adapter on this host; cross-device check needs two")
        rng = np.random.default_rng(200)
        raw = random_q4k(4, rng)
        x = rng.standard_normal(512).astype(np.float32)
        outs = [(r.label, r.matvec(raw, 4, 2, x)) for r in self.runners]
        base_label, base = outs[0]
        for label, got in outs[1:]:
            with self.subTest(pair=(base_label, label)):
                self.assertTrue(np.allclose(got, base, rtol=1e-3, atol=1e-3), np.abs(got - base).max())

    def test_unit_vector_column_on_every_device(self):
        rng = np.random.default_rng(300)
        raw = random_q4k(1, rng)
        x = np.zeros(256, dtype=np.float32)
        x[37] = 1.0
        w = Q.unpack_q4k(raw, 1).reshape(1, 256)
        for r in self.runners:
            with self.subTest(device=r.label):
                got = r.matvec(raw, 1, 1, x)
                self.assertTrue(np.allclose(got, w[:, 37], rtol=1e-3, atol=1e-4))

    def test_zero_input_is_zero_everywhere(self):
        rng = np.random.default_rng(400)
        raw = random_q4k(2, rng)
        for r in self.runners:
            with self.subTest(device=r.label):
                self.assertTrue(np.all(r.matvec(raw, 2, 1, np.zeros(256, dtype=np.float32)) == 0.0))

    def test_multirow_multiblock_parity_tolerance_reported(self):
        rng = np.random.default_rng(500)
        rows, bpr = 9, 3
        raw = random_q4k(rows * bpr, rng)
        x = rng.standard_normal(bpr * 256).astype(np.float32)
        ref = cpu_matvec(raw, rows, bpr, x)
        worst = 0.0
        for r in self.runners:
            got = r.matvec(raw, rows, bpr, x)
            worst = max(worst, float(np.max(np.abs(got - ref))))
        self.assertLess(worst, 1e-2)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CrossGpuParityTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("CROSS_GPU_Q4K_PARITY: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
