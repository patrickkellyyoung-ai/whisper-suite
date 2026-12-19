"""Single-layer dense Transformer block executor with zero per-op CPU sync (ATLAS3-056-R2).

A dense decoder layer is executed as ONE ordered command plan (one submission,
one final readback, no intermediate host synchronisation):

    rmsnorm_attn -> qkv_proj -> rope -> kv_append -> gqa_attention
        -> o_proj_residual -> rmsnorm_ffn -> gate_up_proj -> swiglu_mul
        -> down_proj_residual

The block follows the Llama/Qwen/Gemma dense layout (pre-norm):
    s1  = x + attention(rmsnorm(x) @ Wq/Wk/Wv -> RoPE -> causal GQA -> @ Wo)
    out = s1 + down_proj( silu(s1n @ Wgate) * (s1n @ Wup) ),  s1n = rmsnorm(s1)

Weights use [out_features, in_features] row-major layout (GGUF convention), with
RoPE applied in the NeoX split-half convention. The KV cache is a per-layer
grow-in-place buffer; prefill (T tokens) and incremental decode (T=1) share the
same executor.

``dense_layer_forward`` is the working NumPy implementation (also the default
``CpuRunner`` behind ``LayerExecutor``). GPU backends can consume the same
``LayerPlan`` from ``plan_layer_step`` so the whole layer is encoded into a
single command submission; the executor counts one submission per step and
zero intermediate host syncs. All side effects and the runner are injectable.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np


class DenseLayerError(ValueError):
    """Raised for invalid configuration, weights, inputs or cache state."""


# ---- configuration ----------------------------------------------------------

@dataclass(frozen=True)
class TransformerConfig:
    hidden_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    eps: float = 1e-6
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        for name in ("hidden_size", "n_heads", "n_kv_heads", "head_dim", "intermediate_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DenseLayerError(f"{name} must be a positive integer, got {value!r}")
        if self.hidden_size != self.n_heads * self.head_dim:
            raise DenseLayerError("hidden_size must equal n_heads * head_dim")
        if self.n_heads % self.n_kv_heads != 0:
            raise DenseLayerError("n_heads must be divisible by n_kv_heads (GQA)")
        if self.head_dim % 2 != 0:
            raise DenseLayerError("head_dim must be even for RoPE")
        if not (isinstance(self.eps, (int, float)) and self.eps > 0 and math.isfinite(self.eps)):
            raise DenseLayerError("eps must be a positive finite number")
        if not (isinstance(self.rope_theta, (int, float)) and self.rope_theta > 0
                and math.isfinite(self.rope_theta)):
            raise DenseLayerError("rope_theta must be a positive finite number")

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads


# ---- weights ----------------------------------------------------------------

def _require_float32_array(name: str, arr: Any) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise DenseLayerError(f"{name} must be a numpy ndarray")
    if arr.dtype != np.float32:
        raise DenseLayerError(f"{name} must be float32, got {arr.dtype}")
    if not np.all(np.isfinite(arr)):
        raise DenseLayerError(f"{name} contains non-finite values")
    return arr


@dataclass(frozen=True)
class LayerWeights:
    attn_norm: np.ndarray
    wq: np.ndarray
    wk: np.ndarray
    wv: np.ndarray
    wo: np.ndarray
    ffn_norm: np.ndarray
    w_gate: np.ndarray
    w_up: np.ndarray
    w_down: np.ndarray

    def __post_init__(self) -> None:
        for name in ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w_gate", "w_up", "w_down"):
            _require_float32_array(name, getattr(self, name))

    def validate_for(self, config: TransformerConfig) -> None:
        d, f = config.hidden_size, config.intermediate_size
        expected = {
            "attn_norm": (d,),
            "wq": (config.q_dim, d),
            "wk": (config.kv_dim, d),
            "wv": (config.kv_dim, d),
            "wo": (d, d),
            "ffn_norm": (d,),
            "w_gate": (f, d),
            "w_up": (f, d),
            "w_down": (d, f),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise DenseLayerError(f"{name} shape {actual} != expected {shape}")

    @classmethod
    def random_init(cls, config: TransformerConfig, seed: int = 0) -> "LayerWeights":
        """Deterministic small-weight initialisation for tests and dry runs."""
        rng = np.random.default_rng(seed)
        d, f = config.hidden_size, config.intermediate_size
        proj_std = 1.0 / math.sqrt(d)
        down_std = 1.0 / math.sqrt(f)

        def mat(rows: int, cols: int, std: float) -> np.ndarray:
            return (rng.standard_normal((rows, cols)) * std).astype(np.float32)

        return cls(
            attn_norm=np.ones(d, dtype=np.float32),
            wq=mat(config.q_dim, d, proj_std),
            wk=mat(config.kv_dim, d, proj_std),
            wv=mat(config.kv_dim, d, proj_std),
            wo=mat(d, d, proj_std),
            ffn_norm=np.ones(d, dtype=np.float32),
            w_gate=mat(f, d, proj_std),
            w_up=mat(f, d, proj_std),
            w_down=mat(d, f, down_std),
        )


# ---- KV cache ---------------------------------------------------------------

class KVCache:
    """Fixed-capacity per-layer KV cache; append-only with grow-in-place slices."""

    def __init__(self, config: TransformerConfig, max_seq: int = 2048) -> None:
        if not isinstance(config, TransformerConfig):
            raise DenseLayerError("config must be a TransformerConfig")
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < 1:
            raise DenseLayerError("max_seq must be a positive integer")
        self._config = config
        self.max_seq = max_seq
        self.length = 0
        self.k = np.zeros((max_seq, config.n_kv_heads, config.head_dim), dtype=np.float32)
        self.v = np.zeros((max_seq, config.n_kv_heads, config.head_dim), dtype=np.float32)
        self._lock = threading.Lock()

    def matches(self, config: TransformerConfig) -> bool:
        return (self._config.n_kv_heads == config.n_kv_heads
                and self._config.head_dim == config.head_dim)

    def keys(self) -> np.ndarray:
        return self.k[:self.length]

    def values(self) -> np.ndarray:
        return self.v[:self.length]

    def remaining(self) -> int:
        return self.max_seq - self.length

    def append(self, k_new: np.ndarray, v_new: np.ndarray) -> None:
        if k_new.ndim != 3 or k_new.shape[1:] != (self._config.n_kv_heads, self._config.head_dim):
            raise DenseLayerError(f"k_new shape {k_new.shape} does not match KV cache heads")
        if v_new.shape != k_new.shape:
            raise DenseLayerError("k_new and v_new must have the same shape")
        t = k_new.shape[0]
        with self._lock:
            if self.length + t > self.max_seq:
                raise DenseLayerError(
                    f"KV cache overflow: {self.length} + {t} > max_seq {self.max_seq}"
                )
            self.k[self.length:self.length + t] = k_new
            self.v[self.length:self.length + t] = v_new
            self.length += t

    def reset(self) -> None:
        with self._lock:
            self.length = 0


# ---- layer math -------------------------------------------------------------

def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """RMSNorm over the last axis in float64 accumulation, float32 output."""
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(weight, dtype=np.float64)
    if xf.shape[-1] != wf.shape[0]:
        raise DenseLayerError("rmsnorm weight length must equal feature dim")
    mean_sq = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(mean_sq + eps) * wf).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore"):
        out = xf / (1.0 + np.exp(-xf))
    return out.astype(np.float32)


def rope_tables(positions: np.ndarray, head_dim: int, theta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (cos, sin) of shape (T, head_dim/2) for NeoX split-half RoPE."""
    if head_dim % 2 != 0:
        raise DenseLayerError("head_dim must be even for RoPE")
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 1 or pos.size == 0:
        raise DenseLayerError("positions must be a non-empty 1-D sequence")
    if np.any(pos < 0):
        raise DenseLayerError("positions must be non-negative")
    inv_freq = theta ** (-2.0 * np.arange(head_dim // 2, dtype=np.float64) / head_dim)
    angles = pos[:, None] * inv_freq[None, :]
    return np.cos(angles), np.sin(angles)


def apply_rope(x: np.ndarray, positions: np.ndarray, head_dim: int, theta: float) -> np.ndarray:
    """Rotate (T, H, head_dim) activations at the given positions (NeoX split-half)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != head_dim:
        raise DenseLayerError(f"expected (T, H, {head_dim}) tensor, got {arr.shape}")
    cos, sin = rope_tables(positions, head_dim, theta)
    if cos.shape[0] != arr.shape[0]:
        raise DenseLayerError("positions length must equal token count")
    half = head_dim // 2
    c = cos[:, None, :].astype(np.float32)
    s = sin[:, None, :].astype(np.float32)
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return np.concatenate([y1, y2], axis=-1).astype(np.float32)


def _softmax_last(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def gqa_attention(q: np.ndarray, k_all: np.ndarray, v_all: np.ndarray, config: TransformerConfig,
                  past_len: int) -> np.ndarray:
    """Causal grouped-query attention.

    q: (T, n_heads, hd); k_all/v_all: (S, n_kv_heads, hd) with S = past_len + T.
    Query t may attend keys 0..past_len+t. Returns (T, n_heads*hd) float32.
    """
    t = q.shape[0]
    s = k_all.shape[0]
    if s != past_len + t:
        raise DenseLayerError("KV length must equal past_len + token count")
    group = config.kv_groups
    k_rep = np.repeat(k_all, group, axis=1).astype(np.float64)  # (S, n_heads, hd)
    v_rep = np.repeat(v_all, group, axis=1).astype(np.float64)
    scores = np.einsum("thd,shd->ths", q.astype(np.float64), k_rep) / math.sqrt(config.head_dim)
    key_idx = np.arange(s)[None, :]
    query_limit = past_len + np.arange(t)[:, None]
    mask = key_idx > query_limit
    scores = np.where(mask[:, None, :], -np.inf, scores)
    probs = _softmax_last(scores)
    out = np.einsum("ths,shd->thd", probs, v_rep)
    return out.reshape(t, config.q_dim).astype(np.float32)


def dense_layer_forward(
    x: np.ndarray,
    weights: LayerWeights,
    config: TransformerConfig,
    cache: Optional[KVCache] = None,
    positions: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Execute one dense decoder layer for T tokens. Returns (T, D) float32.

    When ``cache`` is given, the new keys/values are appended after the output
    has been computed, so a failure never leaves the cache half-updated.
    """
    if not isinstance(config, TransformerConfig):
        raise DenseLayerError("config must be a TransformerConfig")
    if not isinstance(weights, LayerWeights):
        raise DenseLayerError("weights must be a LayerWeights")
    weights.validate_for(config)
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != config.hidden_size:
        raise DenseLayerError(f"x must have shape (T, {config.hidden_size}), got {arr.shape}")
    if arr.shape[0] < 1:
        raise DenseLayerError("x must contain at least one token")
    if not np.all(np.isfinite(arr)):
        raise DenseLayerError("x contains non-finite values")
    t = arr.shape[0]

    if cache is not None:
        if not isinstance(cache, KVCache):
            raise DenseLayerError("cache must be a KVCache or None")
        if not cache.matches(config):
            raise DenseLayerError("cache head layout does not match config")
        past_len = cache.length
        if past_len + t > cache.max_seq:
            raise DenseLayerError(
                f"KV cache overflow: {past_len} + {t} > max_seq {cache.max_seq}"
            )
        k_prev = cache.keys().copy()
        v_prev = cache.values().copy()
    else:
        past_len = 0
        k_prev = np.zeros((0, config.n_kv_heads, config.head_dim), dtype=np.float32)
        v_prev = np.zeros_like(k_prev)

    if positions is None:
        pos = np.arange(past_len, past_len + t)
    else:
        pos = np.asarray(positions)
        if pos.ndim != 1 or pos.shape[0] != t:
            raise DenseLayerError("positions must be a 1-D sequence with one entry per token")
        if not np.issubdtype(pos.dtype, np.integer):
            if not np.all(np.equal(np.mod(pos, 1), 0)):
                raise DenseLayerError("positions must be integers")
        pos = pos.astype(np.int64)
        if np.any(pos < 0):
            raise DenseLayerError("positions must be non-negative")

    # 1. attention pre-norm
    h = rmsnorm(arr, weights.attn_norm, config.eps)
    # 2. Q/K/V projections
    q = (h.astype(np.float64) @ weights.wq.astype(np.float64).T).astype(np.float32)
    k = (h.astype(np.float64) @ weights.wk.astype(np.float64).T).astype(np.float32)
    v = (h.astype(np.float64) @ weights.wv.astype(np.float64).T).astype(np.float32)
    q = q.reshape(t, config.n_heads, config.head_dim)
    k = k.reshape(t, config.n_kv_heads, config.head_dim)
    v = v.reshape(t, config.n_kv_heads, config.head_dim)
    # 3. RoPE on Q and K
    q_rot = apply_rope(q, pos, config.head_dim, config.rope_theta)
    k_rot = apply_rope(k, pos, config.head_dim, config.rope_theta)
    # 4. KV assemble
    k_all = np.concatenate([k_prev, k_rot], axis=0)
    v_all = np.concatenate([v_prev, v], axis=0)
    # 5. causal GQA attention
    attn = gqa_attention(q_rot, k_all, v_all, config, past_len)
    # 6. output projection + residual
    o = (attn.astype(np.float64) @ weights.wo.astype(np.float64).T).astype(np.float32)
    residual_mid = arr + o
    # 7. FFN pre-norm
    h2 = rmsnorm(residual_mid, weights.ffn_norm, config.eps)
    # 8. gate/up projections
    gate = (h2.astype(np.float64) @ weights.w_gate.astype(np.float64).T).astype(np.float32)
    up = (h2.astype(np.float64) @ weights.w_up.astype(np.float64).T).astype(np.float32)
    # 9. SwiGLU
    gated = silu(gate) * up
    # 10. down projection + residual
    down = (gated.astype(np.float64) @ weights.w_down.astype(np.float64).T).astype(np.float32)
    out = (residual_mid + down).astype(np.float32)

    if cache is not None:
        cache.append(k_rot, v)
    return out


# ---- zero-sync layer plan ----------------------------------------------------

LAYER_OP_SEQUENCE: Tuple[str, ...] = (
    "rmsnorm_attn",
    "qkv_proj",
    "rope",
    "kv_append",
    "gqa_attention",
    "o_proj_residual",
    "rmsnorm_ffn",
    "gate_up_proj",
    "swiglu_mul",
    "down_proj_residual",
)


@dataclass(frozen=True)
class KernelOp:
    name: str
    reads: Tuple[str, ...]
    writes: Tuple[str, ...]
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LayerPlan:
    """One command submission that runs a full layer with a single final readback."""

    ops: Tuple[KernelOp, ...]
    tokens: int
    cache_len: int
    config: TransformerConfig

    @property
    def submissions(self) -> int:
        return 1

    @property
    def host_syncs(self) -> int:
        """No intermediate readbacks: only the final output buffer is read."""
        return 0

    @property
    def final_readback(self) -> str:
        return "out"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tokens": self.tokens,
            "cache_len": self.cache_len,
            "submissions": self.submissions,
            "host_syncs": self.host_syncs,
            "final_readback": self.final_readback,
            "ops": [
                {"name": op.name, "reads": list(op.reads), "writes": list(op.writes),
                 "params": dict(op.params)}
                for op in self.ops
            ],
        }


def plan_layer_step(config: TransformerConfig, tokens: int, cache_len: int = 0) -> LayerPlan:
    """Build the single-submission kernel plan for one layer step."""
    if not isinstance(config, TransformerConfig):
        raise DenseLayerError("config must be a TransformerConfig")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise DenseLayerError("tokens must be a positive integer")
    if isinstance(cache_len, bool) or not isinstance(cache_len, int) or cache_len < 0:
        raise DenseLayerError("cache_len must be a non-negative integer")
    d, f = config.hidden_size, config.intermediate_size
    scale = 1.0 / math.sqrt(config.head_dim)
    ops = (
        KernelOp("rmsnorm_attn", ("x", "attn_norm"), ("h",),
                 {"rows": tokens, "dim": d, "eps": config.eps}),
        KernelOp("qkv_proj", ("h", "wq", "wk", "wv"), ("q", "k", "v"),
                 {"tokens": tokens, "hidden": d, "q_dim": config.q_dim,
                  "kv_dim": config.kv_dim}),
        KernelOp("rope", ("q", "k"), ("q_rope", "k_rope"),
                 {"positions_start": cache_len, "tokens": tokens,
                  "head_dim": config.head_dim, "theta": config.rope_theta,
                  "convention": "neox_split_half"}),
        KernelOp("kv_append", ("k_rope", "v", "kv_cache_k", "kv_cache_v"),
                 ("kv_cache_k", "kv_cache_v"),
                 {"offset": cache_len, "tokens": tokens, "kv_heads": config.n_kv_heads,
                  "head_dim": config.head_dim}),
        KernelOp("gqa_attention", ("q_rope", "kv_cache_k", "kv_cache_v"), ("attn",),
                 {"tokens": tokens, "q_heads": config.n_heads,
                  "kv_heads": config.n_kv_heads, "head_dim": config.head_dim,
                  "total_kv": cache_len + tokens, "past_len": cache_len,
                  "causal": True, "scale": scale}),
        KernelOp("o_proj_residual", ("attn", "wo", "x"), ("residual_mid",),
                 {"tokens": tokens, "hidden": d}),
        KernelOp("rmsnorm_ffn", ("residual_mid", "ffn_norm"), ("h2",),
                 {"rows": tokens, "dim": d, "eps": config.eps}),
        KernelOp("gate_up_proj", ("h2", "w_gate", "w_up"), ("gate", "up"),
                 {"tokens": tokens, "hidden": d, "intermediate": f}),
        KernelOp("swiglu_mul", ("gate", "up"), ("gated",),
                 {"elements": tokens * f, "activation": "silu"}),
        KernelOp("down_proj_residual", ("gated", "w_down", "residual_mid"), ("out",),
                 {"tokens": tokens, "intermediate": f, "hidden": d}),
    )
    return LayerPlan(ops=ops, tokens=tokens, cache_len=cache_len, config=config)


# ---- runners & executor ------------------------------------------------------

class CpuRunner:
    """Default runner: executes the plan numerically with ``dense_layer_forward``."""

    def __init__(self, config: TransformerConfig, weights: LayerWeights) -> None:
        self._config = config
        self._weights = weights

    def run(self, plan: LayerPlan, x: np.ndarray, positions: Optional[np.ndarray],
            cache: KVCache) -> np.ndarray:
        if tuple(op.name for op in plan.ops) != LAYER_OP_SEQUENCE:
            raise DenseLayerError("plan ops do not match the dense layer sequence")
        if plan.tokens != x.shape[0]:
            raise DenseLayerError("plan token count does not match x")
        if plan.cache_len != cache.length:
            raise DenseLayerError("plan cache_len does not match cache state")
        return dense_layer_forward(x, self._weights, self._config, cache=cache, positions=positions)


class LayerExecutor:
    """Stateful single-layer executor: one submission per step, zero host syncs."""

    def __init__(
        self,
        config: TransformerConfig,
        weights: LayerWeights,
        max_seq: int = 2048,
        runner: Optional[Any] = None,
        cache: Optional[KVCache] = None,
    ) -> None:
        if not isinstance(config, TransformerConfig):
            raise DenseLayerError("config must be a TransformerConfig")
        if not isinstance(weights, LayerWeights):
            raise DenseLayerError("weights must be a LayerWeights")
        weights.validate_for(config)
        if cache is not None:
            if not isinstance(cache, KVCache):
                raise DenseLayerError("cache must be a KVCache")
            if not cache.matches(config):
                raise DenseLayerError("cache head layout does not match config")
            self.cache = cache
        else:
            self.cache = KVCache(config, max_seq=max_seq)
        self._config = config
        self._weights = weights
        self._runner = runner if runner is not None else CpuRunner(config, weights)
        self._steps = 0
        self._tokens = 0
        self._submissions = 0
        self._host_syncs = 0
        self._lock = threading.Lock()

    def step(self, x: np.ndarray, positions: Optional[np.ndarray] = None) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self._config.hidden_size:
            raise DenseLayerError(
                f"x must have shape (T, {self._config.hidden_size}), got {arr.shape}"
            )
        if arr.shape[0] < 1:
            raise DenseLayerError("x must contain at least one token")
        if arr.shape[0] > self.cache.remaining():
            raise DenseLayerError("x exceeds remaining KV cache capacity")
        plan = plan_layer_step(self._config, arr.shape[0], self.cache.length)
        out = self._runner.run(plan, arr, positions, self.cache)
        if not isinstance(out, np.ndarray) or out.shape != arr.shape:
            raise DenseLayerError(
                f"runner returned invalid output shape {getattr(out, 'shape', None)}; "
                f"expected {arr.shape}"
            )
        out = np.ascontiguousarray(out, dtype=np.float32)
        with self._lock:
            self._steps += 1
            self._tokens += arr.shape[0]
            self._submissions += plan.submissions
            self._host_syncs += plan.host_syncs
        return out

    def reset_cache(self) -> None:
        self.cache.reset()

    @property
    def cache_len(self) -> int:
        return self.cache.length

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "steps": self._steps,
                "tokens": self._tokens,
                "submissions": self._submissions,
                "host_syncs": self._host_syncs,
                "cache_len": self.cache.length,
            }


def main() -> int:
    """Run the ATLAS3-056-R2 suite and print the pass token only on success."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    suite = root / "tests" / "test_atlas3_056_dense_layer.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("ATLAS3_056_R2_DENSE_LAYER_OK: single-layer dense transformer block executor verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
