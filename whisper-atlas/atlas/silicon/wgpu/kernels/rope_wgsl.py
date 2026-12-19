"""SILICON-178: WGSL Rotary Position Embedding (RoPE) shader.

One kernel, four styles (``style`` uniform):

* ``neox`` (0) — rotate-half pairing (GPT-NeoX/LLaMA standard, matching
  ``atlas.silicon.transformer_block.apply_rope``):
  ``out = [x1*cos - x2*sin, x2*cos + x1*sin]`` with
  ``freq_i = theta^(-i/half)``.
* ``normal`` (1) — interleaved pairs (GPT-J): adjacent elements
  rotate, ``freq_i = theta^(-2i/dim)``.
* ``yarn`` (2) — NeoX pairing with NTK-YaRN frequency correction:
  ``ramp_i = clamp((i-low)/(high-low), 0, 1)``,
  ``freq_i = lerp(freq_i/factor, freq_i, ramp_i)`` (extrapolation
  kept at high frequencies, interpolation at low ones), with
  ``low``/``high`` derived from the standard correction-range search
  over ``beta_fast``/``beta_slow`` (see :func:`yarn_correction_range`).
* ``mrope`` (3) — NeoX pairing, but each pair's angle uses the
  position coordinate of its section (temporal/height/width split of
  the half-dimension, sections passed as cumulative bounds).

Frequencies are computed in-shader; positions arrive as a
``[seq, 3]`` f32 buffer (only column 0 is read by non-mrope styles).
:func:`cpu_rope` is the identical-semantics NumPy mirror.
"""
from __future__ import annotations

import math

import numpy as np

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

MAX_DIM = 256
STYLES = {"neox": 0, "normal": 1, "yarn": 2, "mrope": 3}

ROPE_WGSL = r"""
struct Params {
    seq: u32,
    dim: u32,
    style: u32,
    _pad0: u32,
    theta: f32,
    factor: f32,
    yarn_low: f32,
    yarn_high: f32,
    sec0: u32,
    sec1: u32,
};

@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn rope_f32(@builtin(workgroup_id) wg_id: vec3<u32>,
            @builtin(local_invocation_id) lid_: vec3<u32>) {
    let row = wg_id.x;                 // head * seq + tok
    let tok = row % params.seq;
    let dim = params.dim;
    let half = dim / 2u;
    let base = row * dim;

    for (var j = lid_.x; j < dim; j += 256u) {
        var pair: u32 = 0u;
        var is_second: bool = false;
        var partner: u32 = 0u;
        if (params.style == 1u) {
            pair = j / 2u;
            is_second = (j % 2u) == 1u;
            partner = j ^ 1u;
        } else {
            if (j < half) {
                pair = j;
                partner = j + half;
            } else {
                pair = j - half;
                is_second = true;
                partner = j - half;
            }
        }

        var freq = pow(params.theta, -f32(pair) / f32(half));
        if (params.style == 1u) {
            freq = pow(params.theta, -2.0 * f32(pair) / f32(dim));
        } else if (params.style == 2u) {
            var ramp: f32 = 0.0;
            if (params.yarn_high > params.yarn_low) {
                ramp = clamp((f32(pair) - params.yarn_low)
                             / (params.yarn_high - params.yarn_low), 0.0, 1.0);
            }
            freq = freq * (1.0 - ramp) / params.factor + freq * ramp;
        }

        var pos_v: f32 = positions[tok * 3u];
        if (params.style == 3u) {
            var coord: u32 = 0u;
            if (pair >= params.sec1) { coord = 2u; }
            else if (pair >= params.sec0) { coord = 1u; }
            pos_v = positions[tok * 3u + coord];
        }

        let angle = pos_v * freq;
        let c = cos(angle);
        let s = sin(angle);
        let self_v = x_in[base + j];
        let partner_v = x_in[base + partner];
        if (!is_second) {
            out[base + j] = self_v * c - partner_v * s;
        } else {
            out[base + j] = self_v * c + partner_v * s;
        }
    }
}
"""


class RopeError(ValueError):
    pass


def yarn_correction_range(dim: int, theta: float, max_seq_len: int,
                          beta_fast: float = 32.0,
                          beta_slow: float = 1.0) -> tuple[int, int]:
    """Standard NTK-YaRN correction range (low, high) over pair indices."""
    if dim <= 0 or theta <= 1.0 or max_seq_len <= 0:
        raise RopeError("dim/theta/max_seq_len must be positive with theta > 1")
    half = dim // 2
    low = math.floor(math.log(max_seq_len / (dim * beta_fast)) / math.log(theta))
    high = math.ceil(math.log(max_seq_len / (dim * beta_slow)) / math.log(theta))
    return max(low, 0), min(high, half - 1)


def _freqs(x_shape_dim: int, theta: float, style: str, factor: float,
           yarn_low: float, yarn_high: float) -> np.ndarray:
    half = x_shape_dim // 2
    i = np.arange(half, dtype=np.float64)
    if style == "normal":
        return theta ** (-2.0 * i / x_shape_dim)
    freqs = theta ** (-i / half)
    if style == "yarn":
        if yarn_high > yarn_low:
            ramp = np.clip((i - yarn_low) / (yarn_high - yarn_low), 0.0, 1.0)
        else:
            ramp = np.zeros_like(i)
        freqs = freqs * (1.0 - ramp) / factor + freqs * ramp
    return freqs


def _validate_positions(shape, positions, style, theta, mrope_sections):
    _heads, seq, dim = shape
    if dim % 2 or dim > MAX_DIM:
        raise RopeError(f"head_dim must be even and <= {MAX_DIM}, got {dim}")
    if style not in STYLES:
        raise RopeError(f"unknown style {style!r}; expected one of {sorted(STYLES)}")
    if theta <= 0:
        raise RopeError(f"theta must be > 0, got {theta}")
    pos = np.asarray(positions)
    if style == "mrope":
        if pos.ndim != 2 or pos.shape != (seq, 3):
            raise RopeError(f"mrope positions must be [seq, 3], got {pos.shape}")
        if sum(mrope_sections) != dim // 2:
            raise RopeError(
                f"mrope sections {mrope_sections} must sum to dim/2={dim // 2}")
    else:
        if pos.ndim != 1 or pos.shape[0] != seq:
            raise RopeError(f"positions must be [seq]={seq}, got {pos.shape}")
    return pos


def cpu_rope(x: np.ndarray, positions: np.ndarray, *, style: str = "neox",
             theta: float = 10000.0, factor: float = 1.0,
             yarn_low: float = 0.0, yarn_high: float = 0.0,
             mrope_sections: tuple[int, ...] = (16, 24, 24)) -> np.ndarray:
    """NumPy mirror. x: [heads, seq, dim]; positions: [seq] or [seq, 3]."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise RopeError(f"x must be [heads, seq, dim], got {x.shape}")
    _heads, seq, dim = x.shape
    pos = _validate_positions(x.shape, positions, style, theta,
                              mrope_sections).astype(np.float64)
    if style != "mrope":
        pos = np.stack([pos, pos, pos], axis=1)

    half = dim // 2
    freqs = _freqs(dim, theta, style, factor, yarn_low, yarn_high)
    out = np.zeros_like(x)
    for t in range(seq):
        if style == "mrope":
            bounds = np.cumsum([0] + list(mrope_sections))
            angles = np.empty(half)
            for section in range(3):
                lo, hi = bounds[section], bounds[section + 1]
                angles[lo:hi] = pos[t, section] * freqs[lo:hi]
        else:
            angles = pos[t, 0] * freqs
        cos, sin = np.cos(angles), np.sin(angles)
        xt = x[:, t, :]
        if style == "normal":
            x1, x2 = xt[:, 0::2], xt[:, 1::2]
            rotated = np.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
            out[:, t, :] = rotated.reshape(xt.shape)
        else:
            x1, x2 = xt[:, :half], xt[:, half:]
            out[:, t, :] = np.concatenate(
                [x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return out.astype(np.float32)


def _uniform_params(seq, dim, style_name, theta, factor, yarn_low, yarn_high,
                    sections) -> np.ndarray:
    sec = list(sections) + [0, 0, 0]
    params = np.zeros(1, dtype=[("seq", "<u4"), ("dim", "<u4"), ("style", "<u4"),
                                ("pad0", "<u4"), ("theta", "<f4"), ("factor", "<f4"),
                                ("yarn_low", "<f4"), ("yarn_high", "<f4"),
                                ("sec0", "<u4"), ("sec1", "<u4")])
    params["seq"], params["dim"], params["style"] = seq, dim, STYLES[style_name]
    params["theta"], params["factor"] = float(theta), float(factor)
    params["yarn_low"], params["yarn_high"] = float(yarn_low), float(yarn_high)
    # Cumulative half-dim bounds: sec0 = end of section 0, sec1 = end of section 1.
    params["sec0"] = int(sec[0])
    params["sec1"] = int(sec[0] + sec[1])
    return params


class GpuRope:
    def __init__(self, driver: WgpuComputeDriver):
        self._drv = driver
        self._pipeline = driver.compile_compute(ROPE_WGSL, entry_point="rope_f32")

    def apply(self, x, positions, *, style: str = "neox", theta: float = 10000.0,
              factor: float = 1.0, yarn_low: float = 0.0, yarn_high: float = 0.0,
              mrope_sections: tuple[int, ...] = (16, 24, 24)) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise RopeError(f"x must be [heads, seq, dim], got {x.shape}")
        # Reuse CPU validation for shape/style/parameter errors.
        _validate_positions(x.shape, positions, style, theta, mrope_sections)
        heads, seq, dim = x.shape
        pos = np.asarray(positions, dtype=np.float32)
        if style == "mrope":
            pos3 = pos.reshape(seq, 3)
        else:
            pos3 = np.stack([pos.reshape(-1)] * 3, axis=1).astype(np.float32)
        drv = self._drv
        bx = drv.create_storage_buffer(x.reshape(-1), read_only=True)
        bp = drv.create_storage_buffer(np.ascontiguousarray(pos3.reshape(-1)),
                                       read_only=True)
        bout = drv.create_empty_storage_buffer(x.nbytes)
        params = _uniform_params(seq, dim, style, theta, factor,
                                 yarn_low, yarn_high, mrope_sections)
        bparams = drv.create_uniform_buffer(params)
        drv.dispatch(self._pipeline, [bx, bp, bout, bparams], (heads * seq, 1, 1))
        return drv.read_buffer(bout, np.float32, (heads, seq, dim))


def rope_gpu(driver: WgpuComputeDriver, x, positions, **kwargs) -> np.ndarray:
    return GpuRope(driver).apply(x, positions, **kwargs)


__all__ = [
    "RopeError", "MAX_DIM", "STYLES", "ROPE_WGSL", "yarn_correction_range",
    "cpu_rope", "GpuRope", "rope_gpu",
]
