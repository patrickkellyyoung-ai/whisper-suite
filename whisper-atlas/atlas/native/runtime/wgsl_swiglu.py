"""WGSL fused SwiGLU / GeGLU activation and elementwise multiply (ATLAS3-045-R2).

Given a gate tensor g and an up-projection u of the same shape, the feed-forward
gating step computes, elementwise:

    SwiGLU:  out = silu(g) * u           silu(x) = x * sigmoid(x)
    GeGLU:   out = gelu(g) * u           gelu(x) = 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))

Both activations are evaluated in the shader, so the intermediate ``silu(g)`` never
goes to memory. Inputs beyond the point where the activation saturates are clamped
so that exp() and tanh() never overflow inside WGSL.

``swiglu(gate, up, mode)`` with mode ``"swiglu"`` or ``"geglu"`` returns float32.
"""

from __future__ import annotations

import numpy as np

WORKGROUP = 256
MODES = {"swiglu": 0, "geglu": 1}

WGSL_SWIGLU = """
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> params: array<u32>;   // [n, mode]

fn silu(x: f32) -> f32 {
    if (x < -40.0) {
        return 0.0;
    }
    return x / (1.0 + exp(-x));
}

fn gelu_tanh(x: f32) -> f32 {
    if (x > 10.0) {
        return x;
    }
    if (x < -10.0) {
        return 0.0;
    }
    let c = 0.7978845608028654;
    return 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = params[0];
    if (i >= n) {
        return;
    }
    let g = gate[i];
    var a: f32;
    if (params[1] == 0u) {
        a = silu(g);
    } else {
        a = gelu_tanh(g);
    }
    out[i] = a * up[i];
}
"""


class SwiGLUError(ValueError):
    """Raised for shape, dtype, mode or value problems."""


def reference(gate: np.ndarray, up: np.ndarray, mode: str) -> np.ndarray:
    """float64 reference for the tests."""
    g = gate.astype(np.float64)
    if mode == "swiglu":
        act = g / (1.0 + np.exp(-g))
    else:
        act = 0.5 * g * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (g + 0.044715 * g ** 3)))
    return act * up.astype(np.float64)


def validate(gate: np.ndarray, up: np.ndarray, mode: str) -> int:
    if mode not in MODES:
        raise SwiGLUError(f"mode must be one of {sorted(MODES)}")
    if gate.shape != up.shape or gate.size == 0:
        raise SwiGLUError("gate and up must be non-empty and the same shape")
    for name, arr in (("gate", gate), ("up", up)):
        if arr.dtype != np.float32:
            raise SwiGLUError(f"{name} must be float32")
        if not np.all(np.isfinite(arr)):
            raise SwiGLUError(f"{name} contains non-finite values")
    return int(gate.size)


class SwiGLUKernel:
    def __init__(self, power_preference: str = "high-performance") -> None:
        try:
            import wgpu  # type: ignore
        except ImportError as exc:
            raise SwiGLUError("the wgpu package is required") from exc
        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise SwiGLUError("no WebGPU adapter available")
        self.adapter_name = adapter.info.get("device", "")
        self._device = adapter.request_device_sync()
        module = self._device.create_shader_module(code=WGSL_SWIGLU)
        self._pipeline = self._device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )

    def __call__(self, gate: np.ndarray, up: np.ndarray, mode: str = "swiglu") -> np.ndarray:
        n = validate(gate, up, mode)
        dev = self._device
        usage = self._wgpu.BufferUsage
        g_flat = np.ascontiguousarray(gate).reshape(-1)
        u_flat = np.ascontiguousarray(up).reshape(-1)
        bufs = [
            dev.create_buffer_with_data(data=g_flat, usage=usage.STORAGE),
            dev.create_buffer_with_data(data=u_flat, usage=usage.STORAGE),
            dev.create_buffer(size=g_flat.nbytes, usage=usage.STORAGE | usage.COPY_SRC),
            dev.create_buffer_with_data(data=np.array([n, MODES[mode]], dtype=np.uint32), usage=usage.STORAGE),
        ]
        entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                   for i, b in enumerate(bufs)]
        bind_group = dev.create_bind_group(layout=self._pipeline.get_bind_group_layout(0), entries=entries)
        encoder = dev.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups((n + WORKGROUP - 1) // WORKGROUP)
        cpass.end()
        dev.queue.submit([encoder.finish()])
        out = np.frombuffer(dev.queue.read_buffer(bufs[2]), dtype=np.float32)
        return out.reshape(gate.shape).copy()


def main() -> int:
    kernel = SwiGLUKernel()
    g = np.array([0.0, 1.0, -2.0], dtype=np.float32)
    u = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    got = kernel(g, u, "swiglu")
    want = reference(g, u, "swiglu").astype(np.float32)
    assert np.allclose(got, want, rtol=1e-5, atol=1e-6), (got, want)
    print("wgsl_swiglu self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
