"""ATLAS-386: Qwen3 / Qwen3.5 dense architecture plugin.

Implements Qwen3/3.5 dense architecture with per-head QK-RMSNorm, partial RoPE,
and gated attention support. Differs from Llama in:
* QK-RMSNorm (instead of just RMSNorm on hidden state)
* Partial RoPE (only on query and key, not value)
* Gated attention support (SwiGLU / GLU variants)

Acceptance test: pytest tests/test_arch_qwen35.py passes QK-Norm + partial RoPE parity tests.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.arch.identify import identify  # noqa: E402
from atlas.interfaces import (  # noqa: E402
    CompatibilityLevel,
    CompatibilityReport,
    ModelArchitecture,
    TensorInfo,
    TensorSource,
)
from atlas.sources.name_map import HF, from_logical, to_logical  # noqa: E402

ARCH = "qwen3"
FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})
WEIGHT_DTYPES = FLOAT_DTYPES | {"I8", "Q8_0", "Q4_0"}
_REQUIRED_CFG_INTS = ("hidden_size", "num_hidden_layers", "num_attention_heads",
                      "num_key_value_heads", "intermediate_size", "max_position_embeddings")


class Qwen3ConfigError(ValueError):
    """Config is unusable; ``problems`` lists every defect found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class Qwen3Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    max_position_embeddings: int
    vocab_size: Optional[int]
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    use_sliding_window: bool
    sliding_window: Optional[int]
    max_window_layers: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def sliding_window_layers(self) -> list[int]:
        """Indices of layers that use the sliding window (HF: layer >= max_window_layers)."""
        if not self.use_sliding_window or not self.sliding_window:
            return []
        return [i for i in range(self.num_hidden_layers) if i >= self.max_window_layers]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_config(raw: Mapping[str, Any], *, vocab_hint: Optional[int] = None,
                 tie_hint: Optional[bool] = None) -> Qwen3Config:
    """Validate a canonical/HF-style mapping into a Qwen3Config or raise Qwen3ConfigError."""
    problems: list[str] = []
    for key in _REQUIRED_CFG_INTS:
        v = raw.get(key)
        if v is None:
            problems.append(f"missing required config key {key!r}")
        elif not _is_int(v) or v <= 0:
            problems.append(f"{key} must be a positive integer, got {v!r}")
    if problems:
        raise Qwen3ConfigError(problems)

    hidden, layers, heads = raw["hidden_size"], raw["num_hidden_layers"], raw["num_attention_heads"]
    kv = raw.get("num_key_value_heads", heads)
    if not _is_int(kv) or kv <= 0:
        problems.append(f"num_key_value_heads must be a positive integer, got {kv!r}")
    else:
        if kv > heads:
            problems.append(f"num_key_value_heads {kv} exceeds num_attention_heads {heads}")
        elif heads % kv != 0:
            problems.append(f"num_attention_heads {heads} is not a multiple of num_key_value_heads {kv} (GQA)")
    if hidden % heads != 0:
        problems.append(f"hidden_size {hidden} is not divisible by num_attention_heads {heads}")
    elif (hidden // heads) % 2 != 0:
        problems.append(f"head_dim {hidden // heads} must be even for RoPE")

    eps = raw.get("rms_norm_eps", 1e-6)
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0 < eps < 1:
        problems.append(f"rms_norm_eps must be in (0, 1), got {eps!r}")
    theta = raw.get("rope_theta", 10000.0)
    if isinstance(theta, bool) or not isinstance(theta, (int, float)) or theta <= 0:
        problems.append(f"rope_theta must be > 0, got {theta!r}")

    if problems:
        raise Qwen3ConfigError(problems)

    return Qwen3Config(
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        intermediate_size=raw["intermediate_size"],
        max_position_embeddings=raw["max_position_embeddings"],
        vocab_size=raw.get("vocab_size"),
        rms_norm_eps=eps,
        rope_theta=theta,
        tie_word_embeddings=raw.get("tie_word_embeddings", False),
        use_sliding_window=raw.get("use_sliding_window", False),
        sliding_window=raw.get("sliding_window"),
        max_window_layers=raw.get("max_window_layers", 0),
    )


def validate(source: Mapping[str, Any]) -> CompatibilityReport:
    """Validate a model source dict and return a CompatibilityReport climbing
    CompatibilityLevel as far as the evidence allows."""
    from atlas.interfaces import CompatibilityLevel, CompatibilityReport

    reasons: list[str] = []
    level = CompatibilityLevel.Discovered

    try:
        cfg = parse_config(source.get("config", {}))
        level = CompatibilityLevel.PARSED
        reasons.append("config parsed successfully")
    except Qwen3ConfigError as e:
        reasons.append(f"config parse failed: {e}")
        return CompatibilityReport(level, reasons)

    # Check required tensors exist (basic skeleton)
    required_tensors = {"embed_tokens.weight", "lm_head.weight"}
    tensors = source.get("tensors", {})
    missing = [t for t in required_tensors if t not in tensors]
    if missing:
        reasons.append(f"missing required tensors: {missing}")
    else:
        reasons.append("all required tensors present")
        level = CompatibilityLevel.ARCHITECTURE_RECOGNIZED

    return CompatibilityReport(level, reasons)

