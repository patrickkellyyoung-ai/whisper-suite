"""Gemma-style soft-capping of logits and attention scores (WGSL kernel + launcher).

Gemma 2 bounds logits and attention scores smoothly instead of clipping them:

    softcap(x; cap) = cap * tanh(x / cap)

For |x| much smaller than cap this is close to the identity, and it approaches +/-cap
for large |x| without a discontinuity. The kernel applies it elementwise to a float32
buffer, which covers both the final LM-head logits and the pre-softmax attention scores.

WGSL has no tanh builtin, so tanh is written in terms of exp in a form that is stable for
large |y|:  tanh(y) = sign(y) * (1 - e^{-2|y|}) / (1 + e^{-2|y|}).

Deliverable: whisper_atlas/atlas/native/runtime/logit_softcap.py
"""
from __future__ import annotations

import struct
import sys

import numpy as np

WORKGROUP = 64

WGSL_SOURCE = """
struct Params {
    n: u32,
    cap: f32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

fn tanh_stable(y: f32) -> f32 {
    let a = abs(y);
    let e = exp(-2.0 * a);
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, y >= 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) {
        return;
    }
    let x = src[i];
    dst[i] = params.cap * tanh_stable(x / params.cap);
}
"""


def softcap_reference(x: np.ndarray, cap: float) -> np.ndarray:
    """CPU reference: cap * tanh(x / cap), in float32."""
    if cap <= 0:
        raise ValueError("cap must be positive")
    x = np.asarray(x, dtype=np.float32)
    return (np.float32(cap) * np.tanh(x / np.float32(cap))).astype(np.float32)


class SoftCap:
    """Runs the elementwise soft-cap kernel on a WebGPU adapter."""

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

    def apply(self, x: np.ndarray, cap: float) -> np.ndarray:
        wgpu = self._wgpu
        if cap <= 0:
            raise ValueError("cap must be positive")
        flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        n = flat.size
        if n == 0:
            raise ValueError("input must not be empty")
        src = self.device.create_buffer_with_data(data=flat.tobytes(), usage=wgpu.BufferUsage.STORAGE)
        size = n * 4
        dst = self.device.create_buffer(
            size=size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
        )
        params = self.device.create_buffer_with_data(
            data=struct.pack("<If", n, float(cap)) + struct.pack("<II", 0, 0),
            usage=wgpu.BufferUsage.UNIFORM,
        )
        bind = self.device.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": src, "offset": 0, "size": size}},
                {"binding": 1, "resource": {"buffer": dst, "offset": 0, "size": size}},
                {"binding": 2, "resource": {"buffer": params, "offset": 0, "size": params.size}},
            ],
        )
        enc = self.device.create_command_encoder()
        cpass = enc.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind)
        cpass.dispatch_workgroups((n + WORKGROUP - 1) // WORKGROUP, 1, 1)
        cpass.end()
        self.device.queue.submit([enc.finish()])
        data = self.device.queue.read_buffer(dst)
        return np.frombuffer(bytes(data), dtype=np.float32).reshape(np.shape(x)).copy()


def main() -> int:
    """Self-check: logits spanning the cap on both sides, against the CPU reference."""
    x = np.linspace(-200.0, 200.0, 1001, dtype=np.float32).reshape(7, 143)
    got = SoftCap().apply(x, cap=30.0)
    ref = softcap_reference(x, 30.0)
    assert got.shape == x.shape
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-4), float(np.abs(got - ref).max())
    assert float(np.abs(got).max()) <= 30.0 + 1e-4
    print("LOGIT_SOFTCAP_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
