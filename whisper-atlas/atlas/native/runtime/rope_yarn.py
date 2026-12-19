"""RoPE YaRN & NTK-aware dynamic long-context frequency scaler (ATLAS3-044).

Pillar 2 of Whisper ATLAS v3.0 Zero-Wrapper: GPU-resident transformer forward.

Computes the rotary position embedding inverse frequencies under the three
long-context strategies used by modern GGUF models, in pure Python math so the
same code drives both CPU reference paths and table generation for the WGSL/CUDA
RoPE kernels:

  * ``none``   - classic RoPE: ``freq_i = base ** (-2i / head_dim)``
  * ``ntk``    - NTK-aware base scaling: ``theta' = base * alpha ** (d / (d - 2))``
  * ``yarn``   - YaRN NTK-by-parts: low-frequency dims interpolated by
                 ``1/alpha``, high-frequency dims extrapolated, smooth ramp
                 between ``beta_fast`` / ``beta_low`` rotations, plus the YaRN
                 attention magnitude scale ``0.1 * ln(alpha) + 1``
  * ``linear`` - position interpolation (``inv_freq / alpha``)

``dynamic_ntk`` applies NTK scaling only once the sequence exceeds the model's
original context length. Tables and ``apply_rope`` use the NeoX split-half
convention (pair ``i`` with ``i + head_dim/2``).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PASS_TOKEN = "ATLAS3_044_OK"

METHOD_NONE = "none"
METHOD_LINEAR = "linear"
METHOD_NTK = "ntk"
METHOD_NTK_DYNAMIC = "ntk_dynamic"
METHOD_YARN = "yarn"

DEFAULT_THETA_BASE = 10000.0
DEFAULT_BETA_FAST = 32.0
DEFAULT_BETA_LOW = 1.0
DEFAULT_ORIGINAL_CONTEXT = 2048
SUPPORTED_METHODS = (METHOD_NONE, METHOD_LINEAR, METHOD_NTK,
                     METHOD_NTK_DYNAMIC, METHOD_YARN)


class RopeScalingError(ValueError):
    """Raised for invalid RoPE scaling configuration or inputs."""


@dataclass(frozen=True)
class RopeScalingConfig:
    method: str = METHOD_NONE
    factor: float = 1.0
    original_max_position: int = DEFAULT_ORIGINAL_CONTEXT
    beta_fast: float = DEFAULT_BETA_FAST
    beta_low: float = DEFAULT_BETA_LOW
    theta_base: float = DEFAULT_THETA_BASE
    attention_factor: Optional[float] = None

    def validate(self) -> None:
        if self.method not in SUPPORTED_METHODS:
            raise RopeScalingError(
                f"unknown RoPE scaling method {self.method!r}; expected one of {SUPPORTED_METHODS}")
        if not math.isfinite(self.factor) or self.factor < 1.0:
            raise RopeScalingError(f"scaling factor must be >= 1, got {self.factor}")
        if self.original_max_position <= 0:
            raise RopeScalingError(
                f"original_max_position must be positive, got {self.original_max_position}")
        if self.theta_base <= 0 or not math.isfinite(self.theta_base):
            raise RopeScalingError(f"theta_base must be positive, got {self.theta_base}")
        if self.beta_low <= 0 or self.beta_fast <= self.beta_low:
            raise RopeScalingError(
                f"require 0 < beta_low < beta_fast, got {self.beta_low}, {self.beta_fast}")
        if self.attention_factor is not None and self.attention_factor <= 0:
            raise RopeScalingError("attention_factor must be positive")

    @property
    def mscale(self) -> float:
        """YaRN attention magnitude factor (0.1*ln(factor)+1 unless overridden)."""
        if self.attention_factor is not None:
            return float(self.attention_factor)
        if self.method != METHOD_YARN or self.factor <= 1.0:
            return 1.0
        return 0.1 * math.log(self.factor) + 1.0


def yarn_mscale(factor: float) -> float:
    """Standard YaRN attention scale factor for a context extension factor."""
    if factor < 1.0:
        raise RopeScalingError("factor must be >= 1")
    return 0.1 * math.log(factor) + 1.0 if factor > 1.0 else 1.0


def find_correction_dim(num_rotations: float, dim: int, base: float,
                        max_position: int) -> float:
    """Dimension index at which a frequency completes ``num_rotations`` turns."""
    if num_rotations <= 0:
        raise RopeScalingError("num_rotations must be positive")
    ratio = max_position / (num_rotations * 2.0 * math.pi)
    if ratio <= 0:
        raise RopeScalingError("invalid max_position for rotation search")
    return dim * math.log(ratio) / (2.0 * math.log(base))


def find_correction_range(dim: int, base: float, max_position: int,
                          beta_fast: float = DEFAULT_BETA_FAST,
                          beta_low: float = DEFAULT_BETA_LOW) -> Tuple[float, float]:
    """Return the (low, high) pair-index ramp bounds for YaRN interpolation."""
    low = max(0.0, math.floor(find_correction_dim(beta_fast, dim, base, max_position)))
    high = min(float(dim - 1),
               math.ceil(find_correction_dim(beta_low, dim, base, max_position)))
    if low == high:
        low -= 0.001
        high += 0.001
    return low, high


def linear_ramp_factor(low: float, high: float, half_dim: int) -> List[float]:
    if half_dim <= 0:
        raise RopeScalingError("half_dim must be positive")
    span = high - low
    if span <= 0:
        return [1.0 if i <= low else 0.0 for i in range(half_dim)]
    ramp = []
    for i in range(half_dim):
        t = (i - low) / span
        ramp.append(min(1.0, max(0.0, t)))
    return ramp


def _check_head_dim(head_dim: int) -> None:
    if not isinstance(head_dim, int) or head_dim <= 1 or head_dim % 2 != 0:
        raise RopeScalingError(f"head_dim must be an even integer > 1, got {head_dim!r}")


def base_inv_freq(head_dim: int, theta_base: float = DEFAULT_THETA_BASE) -> List[float]:
    """Classic RoPE inverse frequencies for each frequency-pair index."""
    _check_head_dim(head_dim)
    if theta_base <= 0:
        raise RopeScalingError("theta_base must be positive")
    half = head_dim // 2
    return [1.0 / (theta_base ** (2.0 * i / head_dim)) for i in range(half)]


def linear_inv_freq(head_dim: int, factor: float,
                    theta_base: float = DEFAULT_THETA_BASE) -> List[float]:
    if factor < 1.0:
        raise RopeScalingError("factor must be >= 1")
    return [f / factor for f in base_inv_freq(head_dim, theta_base)]


def ntk_aware_theta(theta_base: float, head_dim: int, factor: float) -> float:
    """NTK-aware scaled base: base * alpha ** (d / (d - 2))."""
    _check_head_dim(head_dim)
    if factor < 1.0:
        raise RopeScalingError("factor must be >= 1")
    return theta_base * (factor ** (head_dim / (head_dim - 2.0)))


def ntk_aware_inv_freq(head_dim: int, factor: float,
                       theta_base: float = DEFAULT_THETA_BASE) -> List[float]:
    """NTK-aware inverse frequencies (equivalent to scaling theta_base)."""
    _check_head_dim(head_dim)
    if factor < 1.0:
        raise RopeScalingError("factor must be >= 1")
    scaled_base = ntk_aware_theta(theta_base, head_dim, factor)
    return base_inv_freq(head_dim, scaled_base)


def yarn_inv_freq(head_dim: int, factor: float,
                  theta_base: float = DEFAULT_THETA_BASE,
                  original_max_position: int = DEFAULT_ORIGINAL_CONTEXT,
                  beta_fast: float = DEFAULT_BETA_FAST,
                  beta_low: float = DEFAULT_BETA_LOW) -> List[float]:
    """YaRN NTK-by-parts inverse frequencies."""
    _check_head_dim(head_dim)
    if factor < 1.0:
        raise RopeScalingError("factor must be >= 1")
    if beta_low <= 0 or beta_fast <= beta_low:
        raise RopeScalingError("require 0 < beta_low < beta_fast")
    extrap = base_inv_freq(head_dim, theta_base)
    if factor == 1.0:
        return list(extrap)
    interp = [f / factor for f in extrap]
    low, high = find_correction_range(head_dim, theta_base, original_max_position,
                                      beta_fast, beta_low)
    ramp = linear_ramp_factor(low, high, head_dim // 2)
    return [e * (1.0 - r) + i * r for e, i, r in zip(extrap, interp, ramp)]


def compute_inv_freq(config: RopeScalingConfig, head_dim: int,
                     seq_len: Optional[int] = None) -> List[float]:
    """Compute inverse frequencies for a config; ``seq_len`` drives dynamic NTK."""
    config.validate()
    method = config.method
    if method == METHOD_NONE:
        return base_inv_freq(head_dim, config.theta_base)
    if method == METHOD_LINEAR:
        return linear_inv_freq(head_dim, config.factor, config.theta_base)
    if method == METHOD_NTK:
        return ntk_aware_inv_freq(head_dim, config.factor, config.theta_base)
    if method == METHOD_NTK_DYNAMIC:
        if seq_len is None:
            raise RopeScalingError("dynamic NTK requires seq_len")
        if seq_len <= config.original_max_position:
            return base_inv_freq(head_dim, config.theta_base)
        effective = seq_len / float(config.original_max_position)
        return ntk_aware_inv_freq(head_dim, effective, config.theta_base)
    if method == METHOD_YARN:
        return yarn_inv_freq(head_dim, config.factor, config.theta_base,
                             config.original_max_position,
                             config.beta_fast, config.beta_low)
    raise RopeScalingError(f"unsupported method {method!r}")


def dynamic_ntk_factor(seq_len: int, original_max_position: int) -> float:
    """Context-ratio factor used by dynamic NTK (1.0 while within original ctx)."""
    if original_max_position <= 0:
        raise RopeScalingError("original_max_position must be positive")
    if seq_len < 0:
        raise RopeScalingError("seq_len must be >= 0")
    return max(1.0, seq_len / float(original_max_position))


def build_cos_sin(inv_freq: Sequence[float], positions: Iterable[int],
                  head_dim: int, mscale: float = 1.0
                  ) -> Tuple[List[List[float]], List[List[float]]]:
    """Build split-half cos/sin tables of shape (n_positions, head_dim)."""
    _check_head_dim(head_dim)
    if len(inv_freq) != head_dim // 2:
        raise RopeScalingError(
            f"inv_freq has {len(inv_freq)} entries, expected {head_dim // 2}")
    if not math.isfinite(mscale) or mscale <= 0:
        raise RopeScalingError("mscale must be positive and finite")
    cos_rows: List[List[float]] = []
    sin_rows: List[List[float]] = []
    for pos in positions:
        if not isinstance(pos, int) or pos < 0:
            raise RopeScalingError(f"position must be a non-negative integer, got {pos!r}")
        angles = [pos * f for f in inv_freq]
        cos_half = [math.cos(a) * mscale for a in angles]
        sin_half = [math.sin(a) * mscale for a in angles]
        cos_rows.append(cos_half + cos_half)
        sin_rows.append(sin_half + sin_half)
    return cos_rows, sin_rows


def apply_rope(vector: Sequence[float], position: int, inv_freq: Sequence[float],
               mscale: float = 1.0) -> List[float]:
    """Rotate one head vector using the NeoX split-half convention."""
    head_dim = len(vector)
    _check_head_dim(head_dim)
    if len(inv_freq) != head_dim // 2:
        raise RopeScalingError(
            f"inv_freq has {len(inv_freq)} entries, expected {head_dim // 2}")
    if position < 0:
        raise RopeScalingError("position must be >= 0")
    half = head_dim // 2
    out = [0.0] * head_dim
    for i in range(half):
        angle = position * inv_freq[i]
        c = math.cos(angle) * mscale
        s = math.sin(angle) * mscale
        x1 = float(vector[i])
        x2 = float(vector[i + half])
        out[i] = x1 * c - x2 * s
        out[i + half] = x2 * c + x1 * s
    return out


def apply_rope_batch(vectors: Sequence[Sequence[float]], position: int,
                     inv_freq: Sequence[float], mscale: float = 1.0
                     ) -> List[List[float]]:
    return [apply_rope(v, position, inv_freq, mscale) for v in vectors]


def config_from_gguf(metadata: Mapping[str, Any], arch: str,
                     head_dim: int = 128) -> RopeScalingConfig:
    """Build a config from GGUF metadata keys for the given architecture prefix."""
    if not isinstance(metadata, Mapping):
        raise RopeScalingError("metadata must be a mapping")
    base = float(metadata.get(f"{arch}.rope.freq_base", DEFAULT_THETA_BASE))
    factor = float(metadata.get(f"{arch}.rope.scaling.factor",
                                metadata.get(f"{arch}.rope.scaling_factor", 1.0)))
    raw_type = metadata.get(f"{arch}.rope.scaling.type",
                            metadata.get(f"{arch}.rope.scaling_type", "none"))
    type_names = {0: "none", 1: "linear", 2: "yarn", 3: "yarn", 4: "yarn"}
    if isinstance(raw_type, (int, float)) and not isinstance(raw_type, bool):
        method = type_names.get(int(raw_type), "none")
    else:
        method = str(raw_type or "none").strip().lower()
        if method in ("default", ""):
            method = "none"
    original = int(metadata.get(f"{arch}.rope.scaling.original_context_length",
                                metadata.get(f"{arch}.context_length",
                                             DEFAULT_ORIGINAL_CONTEXT)))
    beta_fast = float(metadata.get(f"{arch}.rope.scaling.beta_fast", DEFAULT_BETA_FAST))
    beta_low = float(metadata.get(f"{arch}.rope.scaling.beta_low", DEFAULT_BETA_LOW))
    attn_override = metadata.get(f"{arch}.rope.scaling.attn_factor")
    attention_factor = float(attn_override) if attn_override is not None else None
    cfg = RopeScalingConfig(
        method=method if method in SUPPORTED_METHODS else METHOD_NONE,
        factor=max(1.0, factor),
        original_max_position=max(1, original),
        beta_fast=beta_fast,
        beta_low=beta_low,
        theta_base=base,
        attention_factor=attention_factor,
    )
    cfg.validate()
    return cfg


class RopeScaler:
    """Convenience wrapper around a config for table generation and application."""

    def __init__(self, config: RopeScalingConfig, head_dim: int):
        config.validate()
        _check_head_dim(head_dim)
        self.config = config
        self.head_dim = head_dim

    def inv_freq(self, seq_len: Optional[int] = None) -> List[float]:
        return compute_inv_freq(self.config, self.head_dim, seq_len=seq_len)

    def table(self, max_position: int, seq_len: Optional[int] = None
              ) -> Tuple[List[List[float]], List[List[float]]]:
        if max_position < 0:
            raise RopeScalingError("max_position must be >= 0")
        inv = self.inv_freq(seq_len=seq_len if seq_len is not None else max_position)
        return build_cos_sin(inv, range(max_position + 1), self.head_dim,
                             mscale=self.config.mscale)

    def rotate(self, vector: Sequence[float], position: int,
               seq_len: Optional[int] = None) -> List[float]:
        inv = self.inv_freq(seq_len=seq_len if seq_len is not None else position + 1)
        return apply_rope(vector, position, inv, mscale=self.config.mscale)

    def with_method(self, method: str, **overrides: Any) -> "RopeScaler":
        cfg = replace(self.config, method=method, **overrides)
        cfg.validate()
        return RopeScaler(cfg, self.head_dim)


def main() -> int:
    """Run the ATLAS3-044 test suite and print the pass token on success."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parent / "test_rope_yarn.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    cfg = RopeScalingConfig(method=METHOD_YARN, factor=4.0,
                            original_max_position=2048)
    assert abs(compute_inv_freq(cfg, 64)[0] - 1.0) < 1e-12
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
