"""WGSL RoPE rotary embedding compute shader (standard + NeoX split) (ATLAS3-043-R2).

Two rotary pair conventions are supported by the same kernel, selected per
dispatch (or specialised at compile time with ``build_shader``):

  * ``standard``: adjacent pairs ``(2i, 2i+1)``  (llama.cpp ``rope`` interleaved)
  * ``neox``:     split-half pairs ``(i, i + rotary_dim/2)`` (Llama / Qwen / Gemma)

For a head vector ``x`` and per-token cos/sin tables indexed by pair ``i``::

    out[a] = x[a] * cos * scale - x[b] * sin * scale
    out[b] = x[b] * cos * scale + x[a] * sin * scale

``rotary_dim`` may be smaller than ``head_dim``; the remaining head dimensions
are copied through unchanged.  One workgroup (64 threads) handles one
(token, head) pair and strides over the pair indices.

``apply_rope`` is the float32 numpy reference with identical semantics;
``RopeKernel`` dispatches the WGSL shader through wgpu when a WebGPU adapter
is present.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

TOKEN = "ATLAS3-043-R2_OK"

WORKGROUP = 64
STYLE_STANDARD = "standard"
STYLE_NEOX = "neox"
_STYLE_CODE = {STYLE_STANDARD: 0, STYLE_NEOX: 1}
_STYLE_NAME = {0: STYLE_STANDARD, 1: STYLE_NEOX}

WGSL_ROPE_TEMPLATE = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> cos_tab: array<f32>;
@group(0) @binding(2) var<storage, read> sin_tab: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> params: array<u32>;
// params = [num_tokens, num_heads, head_dim, rotary_dim, style(0=standard,1=neox), scale_bits]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tok = wid.y;
    let head = wid.x;
    let num_tokens = params[0];
    let num_heads = params[1];
    let head_dim = params[2];
    let rotary_dim = params[3];
    let style = __STYLE_EXPR__;
    let scale = bitcast<f32>(params[5]);
    if (tok >= num_tokens || head >= num_heads) {
        return;
    }
    let half = rotary_dim / 2u;
    let base = (tok * num_heads + head) * head_dim;
    let tab = tok * half;

    var i: u32 = lid.x;
    loop {
        if (i >= half) { break; }
        let c = cos_tab[tab + i] * scale;
        let s = sin_tab[tab + i] * scale;
        if (style == 0u) {
            // Standard: interleaved adjacent pairs (2i, 2i+1).
            let i0 = 2u * i;
            let i1 = i0 + 1u;
            let x0 = x[base + i0];
            let x1 = x[base + i1];
            out[base + i0] = x0 * c - x1 * s;
            out[base + i1] = x1 * c + x0 * s;
        } else {
            // NeoX: split-half pairs (i, i + half).
            let x0 = x[base + i];
            let x1 = x[base + i + half];
            out[base + i] = x0 * c - x1 * s;
            out[base + i + half] = x1 * c + x0 * s;
        }
        i = i + 64u;
    }

    // Copy the unrotated tail when rotary_dim < head_dim.
    i = lid.x;
    loop {
        if (i >= head_dim) { break; }
        if (i >= rotary_dim) {
            out[base + i] = x[base + i];
        }
        i = i + 64u;
    }
}
"""

WGSL_ROPE = WGSL_ROPE_TEMPLATE.replace("__STYLE_EXPR__", "params[4]")


def build_shader(style: str) -> str:
    """Return the WGSL source with the style branch fixed at compile time."""
    code = _style_code(style)
    return WGSL_ROPE_TEMPLATE.replace("__STYLE_EXPR__", f"{code}u")


class RopeError(ValueError):
    """Raised for invalid RoPE styles, shapes, dtypes or values."""


def _style_code(style: str) -> int:
    if not isinstance(style, str) or style.lower() not in _STYLE_CODE:
        raise RopeError(f"style must be 'standard' or 'neox', got {style!r}")
    return _STYLE_CODE[style.lower()]


WGSL_ROPE_STANDARD = build_shader(STYLE_STANDARD)
WGSL_ROPE_NEOX = build_shader(STYLE_NEOX)


def inv_freq(rotary_dim: int, theta_base: float = 10000.0) -> np.ndarray:
    """Base inverse frequencies for a rotary width (float32, length rotary_dim/2)."""
    if not isinstance(rotary_dim, int) or isinstance(rotary_dim, bool) \
            or rotary_dim < 2 or rotary_dim % 2 != 0:
        raise RopeError(f"rotary_dim must be an even integer >= 2, got {rotary_dim!r}")
    if not isinstance(theta_base, (int, float)) or isinstance(theta_base, bool) \
            or not math.isfinite(theta_base) or theta_base <= 0:
        raise RopeError("theta_base must be a positive finite number")
    i = np.arange(rotary_dim // 2, dtype=np.float64)
    return (theta_base ** (-2.0 * i / rotary_dim)).astype(np.float32)


def cos_sin_tables(positions, rotary_dim: int,
                   theta_base: float = 10000.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build (cos, sin) float32 tables of shape (len(positions), rotary_dim/2).

    Tables are unscaled; pass the desired ``mscale`` to ``apply_rope`` or
    ``RopeKernel.__call__`` so both paths multiply by it once.
    """
    pos = list(positions)
    if not pos:
        raise RopeError("positions must not be empty")
    for p in pos:
        if not isinstance(p, (int, np.integer)) or isinstance(p, bool) or p < 0:
            raise RopeError(f"positions must be non-negative integers, got {p!r}")
    freqs = inv_freq(rotary_dim, theta_base).astype(np.float64)
    angles = np.asarray(pos, dtype=np.float64)[:, None] * freqs[None, :]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def _validate_inputs(x: np.ndarray, cos: np.ndarray, sin: np.ndarray,
                     style: str, rotary_dim: Optional[int], mscale: float):
    code = _style_code(style)
    if not isinstance(x, np.ndarray) or x.ndim not in (2, 3):
        raise RopeError("x must be a 2-D (tokens, head_dim) or 3-D (tokens, heads, head_dim) array")
    if x.dtype != np.float32:
        raise RopeError("x must be float32")
    if not np.all(np.isfinite(x)):
        raise RopeError("x contains non-finite values")
    tokens = x.shape[0]
    head_dim = x.shape[-1]
    if head_dim < 2 or head_dim % 2 != 0:
        raise RopeError(f"head_dim must be an even integer >= 2, got {head_dim}")
    rdim = head_dim if rotary_dim is None else rotary_dim
    if not isinstance(rdim, int) or isinstance(rdim, bool) or rdim < 2 \
            or rdim % 2 != 0 or rdim > head_dim:
        raise RopeError(f"rotary_dim must be an even integer in 2..{head_dim}, got {rdim!r}")
    half = rdim // 2
    for name, tab in (("cos", cos), ("sin", sin)):
        if not isinstance(tab, np.ndarray) or tab.dtype != np.float32:
            raise RopeError(f"{name} table must be a float32 numpy array")
        if tab.shape != (tokens, half):
            raise RopeError(f"{name} table must have shape ({tokens}, {half}), got {tab.shape}")
        if not np.all(np.isfinite(tab)):
            raise RopeError(f"{name} table contains non-finite values")
    if not (isinstance(mscale, (int, float)) and not isinstance(mscale, bool)
            and math.isfinite(mscale) and mscale > 0):
        raise RopeError("mscale must be a positive finite number")
    return code, rdim, half


def reference(x: np.ndarray, cos: np.ndarray, sin: np.ndarray,
              style: str = STYLE_NEOX, rotary_dim: Optional[int] = None,
              mscale: float = 1.0) -> np.ndarray:
    """Float64 reference result for testing."""
    code, rdim, half = _validate_inputs(x, cos, sin, style, rotary_dim, mscale)
    work = x.astype(np.float64).reshape(x.shape[0], -1, x.shape[-1]).copy()
    c = cos.astype(np.float64) * float(mscale)
    s = sin.astype(np.float64) * float(mscale)
    if code == 0:
        for i in range(half):
            a, b = 2 * i, 2 * i + 1
            x0 = work[:, :, a].copy()
            x1 = work[:, :, b].copy()
            ci = c[:, i][:, None]
            si = s[:, i][:, None]
            work[:, :, a] = x0 * ci - x1 * si
            work[:, :, b] = x1 * ci + x0 * si
    else:
        for i in range(half):
            a, b = i, i + half
            x0 = work[:, :, a].copy()
            x1 = work[:, :, b].copy()
            ci = c[:, i][:, None]
            si = s[:, i][:, None]
            work[:, :, a] = x0 * ci - x1 * si
            work[:, :, b] = x1 * ci + x0 * si
    return work.reshape(x.shape)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray,
               style: str = STYLE_NEOX, rotary_dim: Optional[int] = None,
               mscale: float = 1.0) -> np.ndarray:
    """Float32 numpy implementation of the shader (same shapes and semantics)."""
    _validate_inputs(x, cos, sin, style, rotary_dim, mscale)
    return reference(x, cos, sin, style=style, rotary_dim=rotary_dim,
                     mscale=mscale).astype(np.float32)


class RopeKernel:
    """wgpu compute pipeline for ``WGSL_ROPE``."""

    def __init__(self, power_preference: str = "high-performance") -> None:
        try:
            import wgpu  # type: ignore
        except ImportError as exc:
            raise RopeError("the wgpu package is required") from exc
        self._wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
        if adapter is None:
            raise RopeError("no WebGPU adapter available")
        self.adapter_name = adapter.info.get("device", "")
        self.backend = adapter.info.get("backend_type", "")
        self._device = adapter.request_device_sync()
        module = self._device.create_shader_module(code=WGSL_ROPE)
        self._pipeline = self._device.create_compute_pipeline(
            layout="auto", compute={"module": module, "entry_point": "main"})

    def __call__(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray,
                 style: str = STYLE_NEOX, rotary_dim: Optional[int] = None,
                 mscale: float = 1.0) -> np.ndarray:
        code, rdim, _half = _validate_inputs(x, cos, sin, style, rotary_dim, mscale)
        original_shape = x.shape
        x3 = np.ascontiguousarray(
            x.reshape(x.shape[0], -1, x.shape[-1]) if x.ndim == 2 else x, dtype=np.float32)
        tokens, heads, head_dim = x3.shape
        dev = self._device
        usage = self._wgpu.BufferUsage
        scale_bits = int(np.float32(mscale).view(np.uint32))
        params = np.array([tokens, heads, head_dim, rdim, code, scale_bits],
                          dtype=np.uint32)
        bufs = [
            dev.create_buffer_with_data(data=x3, usage=usage.STORAGE),
            dev.create_buffer_with_data(data=np.ascontiguousarray(cos, dtype=np.float32),
                                        usage=usage.STORAGE),
            dev.create_buffer_with_data(data=np.ascontiguousarray(sin, dtype=np.float32),
                                        usage=usage.STORAGE),
            dev.create_buffer(size=x3.nbytes, usage=usage.STORAGE | usage.COPY_SRC),
            dev.create_buffer_with_data(data=params, usage=usage.STORAGE),
        ]
        entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                   for i, b in enumerate(bufs)]
        bind_group = dev.create_bind_group(
            layout=self._pipeline.get_bind_group_layout(0), entries=entries)
        encoder = dev.create_command_encoder()
        cpass = encoder.begin_compute_pass()
        cpass.set_pipeline(self._pipeline)
        cpass.set_bind_group(0, bind_group)
        cpass.dispatch_workgroups(heads, tokens, 1)
        cpass.end()
        dev.queue.submit([encoder.finish()])
        out = np.frombuffer(dev.queue.read_buffer(bufs[3]), dtype=np.float32).copy()
        return out.reshape(original_shape)


def main() -> int:
    rdim = 8
    positions = [0, 1, 7]
    cos, sin = cos_sin_tables(positions, rdim, theta_base=10000.0)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((len(positions), 2, rdim)).astype(np.float32)
    for style in (STYLE_STANDARD, STYLE_NEOX):
        out = apply_rope(x, cos, sin, style=style)
        assert out.shape == x.shape and out.dtype == np.float32
        # Position 0 is the identity rotation.
        assert np.allclose(out[0], x[0], atol=1e-6)
        # Rotation preserves vector norms for each pair.
        for i in range(rdim // 2):
            a, b = (2 * i, 2 * i + 1) if style == STYLE_STANDARD else (i, i + rdim // 2)
            before = x[:, :, a].astype(np.float64) ** 2 + x[:, :, b].astype(np.float64) ** 2
            after = out[:, :, a].astype(np.float64) ** 2 + out[:, :, b].astype(np.float64) ** 2
            assert np.allclose(before, after, atol=1e-5)
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
