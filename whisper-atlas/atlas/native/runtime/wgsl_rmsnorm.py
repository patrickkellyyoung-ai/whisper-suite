"""WGSL fused residual-add + RMSNorm compute shader and launcher (ATLAS3-041-R2).

For each row of a [rows, D] activation tensor the shader computes, in one pass:

    s     = x + residual                          (the new residual stream)
    y     = s * rsqrt(mean(s * s) + eps) * gamma  (the normalised output)

Both ``s`` and ``y`` are written, so a transformer block gets the next residual and
the normed input from a single dispatch. One workgroup (256 threads) handles one
row: threads stride over D, the sum of squares is reduced in workgroup memory with
a tree of barriers, then every thread writes its share of the output.

``rmsnorm_residual(x, residual, gamma, eps)`` returns ``(y, s)`` as float32 arrays.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

WORKGROUP = 256
MAX_D = 1 << 16

WGSL_RMSNORM = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> residual: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> s_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(5) var<storage, read> params: array<u32>;   // [D, rows, eps as f32 bits]

var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let dim = params[0];
    let rows = params[1];
    let eps = bitcast<f32>(params[2]);
    if (row >= rows) {
        return;
    }
    let base = row * dim;

    // Pass 1: residual add and per-thread partial sum of squares.
    var acc: f32 = 0.0;
    var i: u32 = lid.x;
    loop {
        if (i >= dim) { break; }
        let s = x[base + i] + residual[base + i];
        s_out[base + i] = s;
        acc = acc + s * s;
        i = i + 256u;
    }
    partial[lid.x] = acc;
    workgroupBarrier();

    // Tree reduction in workgroup memory.
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) {
            partial[lid.x] = partial[lid.x] + partial[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    let inv = inverseSqrt(partial[0] / f32(dim) + eps);

    // Pass 2: each thread normalises the same indices it wrote in pass 1.
    i = lid.x;
    loop {
        if (i >= dim) { break; }
        y_out[base + i] = s_out[base + i] * inv * gamma[i];
        i = i + 256u;
    }
}
"""


class RMSNormError(ValueError):
    """Raised for shapes, dtypes or values the RMSNorm kernel cannot take."""


def validate(x: np.ndarray, residual: np.ndarray, gamma: np.ndarray, eps: float) -> Tuple[int, int]:
    if x.ndim != 2:
        raise RMSNormError("x must be a 2-D [rows, D] array")
    rows, dim = x.shape
    if rows <= 0 or dim <= 0 or dim > MAX_D:
        raise RMSNormError(f"rows must be positive and D in 1..{MAX_D}")
    if residual.shape != x.shape:
        raise RMSNormError("residual must have the same shape as x")
    if gamma.shape != (dim,):
        raise RMSNormError(f"gamma must have shape ({dim},)")
    for name, arr in (("x", x), ("residual", residual), ("gamma", gamma)):
        if arr.dtype != np.float32:
            raise RMSNormError(f"{name} must be float32")
        if not np.all(np.isfinite(arr)):
            raise RMSNormError(f"{name} contains non-finite values")
    if not (isinstance(eps, (float, int)) and not isinstance(eps, bool)) or not (eps > 0):
        raise RMSNormError("eps must be a positive number")
    return rows, dim


def reference(x: np.ndarray, residual: np.ndarray, gamma: np.ndarray, eps: float):
    """float64 reference used by the tests."""
    s = x.astype(np.float64) + residual.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(s * s, axis=1, keepdims=True) + eps)
    return s * inv * gamma.astype(np.float64), s


class RMSNormKernel:
    def __init__(self, power_preference: str = "high-performance") -> None:
        try:
            import wgpu  # type: ignore
        except ImportError as exc:
            raise RMSNormError("the wgpu package is required") from exc
        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise RMSNormError("no WebGPU adapter available")
        self.adapter_name = adapter.info.get("device", "")
        self.backend = adapter.info.get("backend_type", "")
        self._device = adapter.request_device_sync()
        module = self._device.create_shader_module(code=WGSL_RMSNORM)
        self._pipeline = self._device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"}
        )

    def __call__(self, x: np.ndarray, residual: np.ndarray, gamma: np.ndarray, eps: float = 1e-6):
        rows, dim = validate(x, residual, gamma, eps)
        dev = self._device
        usage = self._wgpu.BufferUsage
        eps_bits = int(np.float32(eps).view(np.uint32))
        bufs = [
            dev.create_buffer_with_data(data=np.ascontiguousarray(x), usage=usage.STORAGE),
            dev.create_buffer_with_data(data=np.ascontiguousarray(residual), usage=usage.STORAGE),
            dev.create_buffer_with_data(data=np.ascontiguousarray(gamma), usage=usage.STORAGE),
            dev.create_buffer(size=x.nbytes, usage=usage.STORAGE | usage.COPY_SRC),
            dev.create_buffer(size=x.nbytes, usage=usage.STORAGE | usage.COPY_SRC),
            dev.create_buffer_with_data(
                data=np.array([dim, rows, eps_bits], dtype=np.uint32), usage=usage.STORAGE
            ),
        ]
        entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                   for i, b in enumerate(bufs)]
        bind_group = dev.create_bind_group(layout=self._pipeline.get_bind_group_layout(0), entries=entries)
        encoder = dev.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups(rows)  # one workgroup per row
        cpass.end()
        dev.queue.submit([encoder.finish()])
        y = np.frombuffer(dev.queue.read_buffer(bufs[4]), dtype=np.float32).reshape(rows, dim).copy()
        s = np.frombuffer(dev.queue.read_buffer(bufs[3]), dtype=np.float32).reshape(rows, dim).copy()
        return y, s


def main() -> int:
    kernel = RMSNormKernel()
    x = np.array([[3.0, 4.0]], dtype=np.float32)
    r = np.zeros_like(x)
    g = np.ones(2, dtype=np.float32)
    y, s = kernel(x, r, g, eps=1e-9)
    # rms of [3,4] = sqrt(12.5); normalised = [3,4]/sqrt(12.5)
    expected = x / np.sqrt(np.mean(x * x))
    assert np.allclose(y, expected, rtol=1e-5), (y, expected)
    assert np.allclose(s, x)
    print("wgsl_rmsnorm self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
