"""ATLAS-396: RoPE frequency scaling for long contexts (32K-128K).

Four schemes, selected by ``RopeScaling.kind``:

    default   theta^(-2i/d)                       plain RoPE
    linear    inv_freq / factor                   position interpolation
    llama3    per-band: high-frequency bands untouched, low-frequency bands / factor,
              a smooth blend in between (Llama 3.1 / 3.2 / 3.3)
    yarn      NTK-by-parts blend of interpolation and extrapolation per band, plus an
              attention-temperature factor ("mscale") applied to cos/sin (DeepSeek, Qwen, Mistral)

Everything is computed in float64 and only cast at the end, because ``position * inv_freq``
loses real precision in float32 beyond ~8K positions.  ``rope_tables`` is chunkable so a 128K x 128
table never has to exist in one piece (``iter_rope_tables``).

Where the numbers come from: the formulas follow the YaRN paper (Peng et al. 2023) and the Llama 3.1
reference as implemented in Hugging Face ``transformers.modeling_rope_utils``; the test suite checks
this module against that implementation directly and against an independent scalar float64
reference over every position 0..32768.

Config sources
    ``RopeScaling.from_hf(config_dict)``        ``rope_scaling`` / ``rope_parameters`` blocks
    ``RopeScaling.from_gguf(metadata, arch)``   ``{arch}.rope.scaling.*`` keys

Rotation conventions
    ``apply_rope(x, cos, sin, interleaved=False)``  rotate-half (HF / NeoX: pairs (i, i+d/2))
    ``apply_rope(x, cos, sin, interleaved=True)``   adjacent pairs (2i, 2i+1) (original llama.cpp "norm")
    ``rot_dim < head_dim`` rotates only the first ``rot_dim`` features (partial rotary).
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Optional

import numpy as np

PASS_TOKEN = "ATLAS_396_ROPE_SCALING_PASS"

KINDS = ("default", "linear", "llama3", "yarn")
_KIND_ALIASES = {
    "": "default", "none": "default", "default": "default", "linear": "linear",
    "llama3": "llama3", "yarn": "yarn",
}


class RopeScalingError(ValueError):
    """Invalid or unsupported RoPE scaling configuration."""


def _num(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise RopeScalingError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise RopeScalingError(f"{name} must be finite, got {value!r}")
    if positive and v <= 0:
        raise RopeScalingError(f"{name} must be > 0, got {value!r}")
    return v


@dataclass(frozen=True)
class RopeScaling:
    kind: str = "default"
    factor: float = 1.0
    original_max_position: Optional[int] = None  # context the model was trained at
    # llama3
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    # yarn
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    mscale: Optional[float] = None
    mscale_all_dim: Optional[float] = None
    attention_factor: Optional[float] = None  # explicit override of the yarn temperature
    truncate: bool = True

    def __post_init__(self):
        if self.kind not in KINDS:
            raise RopeScalingError(f"unsupported rope scaling kind {self.kind!r}; supported: {', '.join(KINDS)}")
        if self.kind != "default":
            _num(self.factor, "factor", positive=True)
        if self.kind == "linear" and self.factor < 1.0:
            raise RopeScalingError(f"linear factor must be >= 1, got {self.factor}")
        if self.kind in ("llama3", "yarn"):
            if self.original_max_position is None or int(self.original_max_position) <= 0:
                raise RopeScalingError(f"{self.kind} scaling needs original_max_position_embeddings > 0")
        if self.kind == "llama3":
            lo, hi = _num(self.low_freq_factor, "low_freq_factor", positive=True), \
                _num(self.high_freq_factor, "high_freq_factor", positive=True)
            if hi <= lo:
                raise RopeScalingError(f"high_freq_factor ({hi}) must be > low_freq_factor ({lo})")
        if self.kind == "yarn":
            _num(self.beta_fast, "beta_fast", positive=True)
            _num(self.beta_slow, "beta_slow", positive=True)
            if self.beta_fast <= self.beta_slow:
                raise RopeScalingError("beta_fast must be > beta_slow")

    # ----------------------------------------------------------------- constructors
    @classmethod
    def from_hf(cls, config: Optional[Mapping[str, Any]]) -> "RopeScaling":
        """Build from a HF config dict (``rope_scaling`` or ``rope_parameters`` block, or the whole config)."""
        if not config:
            return cls()
        block = config
        for key in ("rope_scaling", "rope_parameters"):
            present = config.get(key)
            if present is None:
                continue
            if not isinstance(present, Mapping):  # never fall back to plain RoPE on a malformed block
                raise RopeScalingError(f"{key} must be an object, got {type(present).__name__}")
            block = present
            break
        raw = block.get("rope_type", block.get("type", "default"))
        kind = _KIND_ALIASES.get(str(raw).lower()) if raw is not None else "default"
        if kind is None:
            raise RopeScalingError(f"unsupported rope scaling type {raw!r}; supported: {', '.join(KINDS)}")
        if kind == "default":
            return cls()
        original = block.get("original_max_position_embeddings", config.get("original_max_position_embeddings"))
        max_pos = config.get("max_position_embeddings")
        factor = block.get("factor")
        if factor is None and original and max_pos:
            factor = float(max_pos) / float(original)
        if factor is None:
            raise RopeScalingError(f"{kind} scaling needs 'factor'")
        if original is None and kind == "yarn" and max_pos:
            original = max_pos
        kw: dict = dict(kind=kind, factor=_num(factor, "factor", positive=True),
                        original_max_position=int(original) if original is not None else None)
        if kind == "llama3":
            kw["low_freq_factor"] = _num(block.get("low_freq_factor", 1.0), "low_freq_factor")
            kw["high_freq_factor"] = _num(block.get("high_freq_factor", 4.0), "high_freq_factor")
        if kind == "yarn":
            kw["beta_fast"] = _num(block.get("beta_fast", 32.0), "beta_fast")
            kw["beta_slow"] = _num(block.get("beta_slow", 1.0), "beta_slow")
            for k in ("mscale", "mscale_all_dim", "attention_factor"):
                if block.get(k) is not None:
                    kw[k] = _num(block[k], k)
            kw["truncate"] = bool(block.get("truncate", True))
        return cls(**kw)

    @classmethod
    def from_gguf(cls, meta: Mapping[str, Any], arch: Optional[str] = None) -> "RopeScaling":
        arch = arch or meta.get("general.architecture")
        if not isinstance(arch, str) or not arch:
            raise RopeScalingError("GGUF metadata has no general.architecture")
        p = f"{arch}.rope.scaling."
        raw = meta.get(p + "type", "none")
        kind = _KIND_ALIASES.get(str(raw).lower())
        if kind is None:
            raise RopeScalingError(f"unsupported GGUF rope scaling type {raw!r}")
        if kind == "default":
            return cls()
        factor = meta.get(p + "factor")
        if factor is None:
            raise RopeScalingError(f"{p}factor missing for {kind} scaling")
        original = meta.get(p + "original_context_length")
        kw: dict = dict(kind=kind, factor=_num(factor, p + "factor", positive=True),
                        original_max_position=int(original) if original is not None else None)
        if kind == "llama3":  # llama.cpp hard-codes these for llama3-type scaling
            kw.update(low_freq_factor=_num(meta.get(p + "low_freq_factor", 1.0), "low_freq_factor"),
                      high_freq_factor=_num(meta.get(p + "high_freq_factor", 4.0), "high_freq_factor"))
        if kind == "yarn":
            if meta.get(p + "yarn_beta_fast") is not None:
                kw["beta_fast"] = _num(meta[p + "yarn_beta_fast"], "yarn_beta_fast")
            if meta.get(p + "yarn_beta_slow") is not None:
                kw["beta_slow"] = _num(meta[p + "yarn_beta_slow"], "yarn_beta_slow")
            if meta.get(p + "yarn_log_multiplier") is not None:
                # llama.cpp stores mscale_all_dim as a log multiplier = 0.1 * mscale_all_dim
                kw["mscale"], kw["mscale_all_dim"] = 1.0, _num(meta[p + "yarn_log_multiplier"], "yarn_log_multiplier") * 10.0
        return cls(**kw)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# --------------------------------------------------------------------------- frequencies
def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    return 1.0 if scale <= 1.0 else 0.1 * mscale * math.log(scale) + 1.0


def yarn_attention_factor(s: RopeScaling) -> float:
    """Temperature multiplied into cos/sin for YaRN (1.0 for every other scheme)."""
    if s.kind != "yarn":
        return 1.0
    if s.attention_factor is not None:
        return float(s.attention_factor)
    if s.mscale is not None and s.mscale_all_dim is not None:
        return _yarn_mscale(s.factor, s.mscale) / _yarn_mscale(s.factor, s.mscale_all_dim)
    return _yarn_mscale(s.factor)


def _correction_dim(num_rotations: float, dim: int, base: float, max_pos: float) -> float:
    return (dim * math.log(max_pos / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def yarn_correction_range(s: RopeScaling, dim: int, base: float) -> tuple[float, float]:
    low = _correction_dim(s.beta_fast, dim, base, s.original_max_position)
    high = _correction_dim(s.beta_slow, dim, base, s.original_max_position)
    if s.truncate:
        low, high = math.floor(low), math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def inv_frequencies(rot_dim: int, theta: float, scaling: Optional[RopeScaling] = None) -> np.ndarray:
    """Scaled inverse frequencies, float64, length ``rot_dim // 2``."""
    if not isinstance(rot_dim, (int, np.integer)) or isinstance(rot_dim, bool) or rot_dim < 2 or rot_dim % 2:
        raise RopeScalingError(f"rot_dim must be an even integer >= 2, got {rot_dim!r}")
    theta = _num(theta, "theta", positive=True)
    s = scaling or RopeScaling()
    pos_freqs = theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / rot_dim)
    base = 1.0 / pos_freqs
    if s.kind == "default":
        return base
    if s.kind == "linear":
        return base / s.factor
    if s.kind == "llama3":
        old = float(s.original_max_position)
        low_wl, high_wl = old / s.low_freq_factor, old / s.high_freq_factor
        wavelen = 2.0 * np.pi / base
        scaled = np.where(wavelen > low_wl, base / s.factor, base)
        smooth = (old / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor)
        blended = (1.0 - smooth) * scaled / s.factor + smooth * scaled
        medium = ~(wavelen < high_wl) & ~(wavelen > low_wl)
        return np.where(medium, blended, scaled)
    # yarn
    interpolation = 1.0 / (s.factor * pos_freqs)
    extrapolation = base
    low, high = yarn_correction_range(s, rot_dim, theta)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(rot_dim // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
    extrapolation_weight = 1.0 - ramp
    return interpolation * (1.0 - extrapolation_weight) + extrapolation * extrapolation_weight


# --------------------------------------------------------------------------- tables
def _check_dtype(dtype) -> np.dtype:
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64), np.dtype(np.float16)):
        raise RopeScalingError(f"table dtype must be float16/32/64, got {dt}")
    return dt


def rope_tables(max_positions: int, rot_dim: int, theta: float, scaling: Optional[RopeScaling] = None,
                *, start: int = 0, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """``(cos, sin)`` for positions ``start .. start+max_positions-1``; shape ``[n, rot_dim // 2]``.

    Angles are computed in float64 and multiplied by the YaRN attention factor (1.0 otherwise).
    """
    if not isinstance(max_positions, (int, np.integer)) or isinstance(max_positions, bool) or max_positions < 0:
        raise RopeScalingError(f"max_positions must be a non-negative integer, got {max_positions!r}")
    if start < 0:
        raise RopeScalingError("start must be >= 0")
    dt = _check_dtype(dtype)
    s = scaling or RopeScaling()
    inv = inv_frequencies(rot_dim, theta, s)
    att = yarn_attention_factor(s)
    angles = np.arange(start, start + max_positions, dtype=np.float64)[:, None] * inv[None, :]
    return (np.cos(angles) * att).astype(dt), (np.sin(angles) * att).astype(dt)


def iter_rope_tables(max_positions: int, rot_dim: int, theta: float, scaling: Optional[RopeScaling] = None,
                     *, chunk: int = 4096, dtype=np.float32) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield ``(start, cos, sin)`` chunks so a 128K table never has to live in one allocation."""
    if chunk <= 0:
        raise RopeScalingError("chunk must be > 0")
    for start in range(0, max_positions, chunk):
        n = min(chunk, max_positions - start)
        cos, sin = rope_tables(n, rot_dim, theta, scaling, start=start, dtype=dtype)
        yield start, cos, sin


def expand_full(table: np.ndarray) -> np.ndarray:
    """``[n, d/2] -> [n, d]`` in HF layout (frequencies repeated for the second half)."""
    return np.concatenate([table, table], axis=-1)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, *, interleaved: bool = False) -> np.ndarray:
    """Rotate ``x[..., seq, head_dim]`` by per-position ``cos/sin[seq, rot_dim//2]``.

    Only the first ``2 * cos.shape[-1]`` features rotate; the rest pass through (partial rotary).
    """
    x = np.asarray(x)
    half = cos.shape[-1]
    rot = 2 * half
    if x.shape[-1] < rot:
        raise RopeScalingError(f"head_dim {x.shape[-1]} is smaller than rot_dim {rot}")
    if x.shape[-2] != cos.shape[0] or cos.shape != sin.shape:
        raise RopeScalingError(f"cos/sin shape {cos.shape}/{sin.shape} does not match sequence length {x.shape[-2]}")
    xr, passthrough = x[..., :rot], x[..., rot:]
    c, s = cos.astype(np.float64), sin.astype(np.float64)
    xf = xr.astype(np.float64)
    if interleaved:
        a, b = xf[..., 0::2], xf[..., 1::2]
        out = np.empty_like(xf)
        out[..., 0::2] = a * c - b * s
        out[..., 1::2] = a * s + b * c
    else:
        a, b = xf[..., :half], xf[..., half:]
        out = np.concatenate([a * c - b * s, a * s + b * c], axis=-1)
    return np.concatenate([out.astype(x.dtype), passthrough], axis=-1)


def describe(scaling: RopeScaling, rot_dim: int, theta: float) -> dict:
    inv = inv_frequencies(rot_dim, theta, scaling)
    base = inv_frequencies(rot_dim, theta, None)
    ratio = inv / base
    return {
        "kind": scaling.kind, "factor": scaling.factor, "rot_dim": rot_dim, "theta": theta,
        "attention_factor": yarn_attention_factor(scaling),
        "bands_unscaled": int(np.sum(np.isclose(ratio, 1.0, rtol=1e-9))),
        "bands_total": int(inv.size),
        "min_ratio": float(ratio.min()), "max_ratio": float(ratio.max()),
    }


def main(argv: Optional[list] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:  # python rope_scaling.py '{"rope_scaling": {...}}' [rot_dim] [theta]
        cfg = RopeScaling.from_hf(json.loads(args[0]))
        d = int(args[1]) if len(args) > 1 else 128
        th = float(args[2]) if len(args) > 2 else 10000.0
        print(json.dumps(describe(cfg, d, th), indent=2))
        return 0
    # Self-check on the Llama-3.1 8B recipe.
    l3 = RopeScaling(kind="llama3", factor=8.0, original_max_position=8192, low_freq_factor=1.0, high_freq_factor=4.0)
    d = describe(l3, 128, 500000.0)
    print(f"llama3.1: {d['bands_unscaled']}/{d['bands_total']} bands untouched, min ratio {d['min_ratio']:.4f}")
    assert d["bands_unscaled"] > 0 and abs(d["min_ratio"] - 1 / 8) < 1e-9
    yarn = RopeScaling(kind="yarn", factor=4.0, original_max_position=32768)
    d = describe(yarn, 128, 1000000.0)
    print(f"yarn x4  : attention factor {d['attention_factor']:.6f}, ratio range {d['min_ratio']:.4f}..{d['max_ratio']:.4f}")
    assert abs(d["attention_factor"] - (0.1 * math.log(4) + 1)) < 1e-12
    n = 0
    for _, cos, sin in iter_rope_tables(131072, 128, 500000.0, l3, chunk=8192):
        assert np.isfinite(cos).all() and np.isfinite(sin).all()
        n += cos.shape[0]
    print(f"streamed {n} positions of 128K llama3 tables in chunks")
    assert n == 131072
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
