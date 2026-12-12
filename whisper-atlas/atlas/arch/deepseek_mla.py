"""DeepSeek-V2 Multi-Head Latent Attention (MLA) op (ATLAS-388).

MLA compresses the per-token key/value state instead of caching full K and V:

1. ``kv_a_proj`` projects the hidden state to a low-rank latent
   (``kv_lora_rank``) plus a shared decoupled RoPE key (``qk_rope_head_dim``).
2. The latent is RMS-normalised and expanded by ``kv_b_proj`` into per-head
   ``k_nope`` and ``v``.
3. RoPE is *decoupled*: it is applied only to the ``qk_rope_head_dim`` slice of
   the queries and to the shared positional key, never to ``k_nope``.

The cache therefore holds only the normalised latent and the roped positional
key, which is what makes MLA's KV footprint small.

This module is deliberately NumPy-only (no torch), so it runs on the CPU test
environment.

Pass token on self-test: ATLAS-388 PASS
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MLAConfig:
    hidden_size: int
    num_heads: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    kv_lora_rank: int
    rope_theta: float = 10_000.0
    rms_eps: float = 1e-6

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def scale(self) -> float:
        return 1.0 / math.sqrt(self.qk_head_dim)

    def validate(self) -> None:
        fields = {
            "hidden_size": self.hidden_size,
            "num_heads": self.num_heads,
            "qk_nope_head_dim": self.qk_nope_head_dim,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "v_head_dim": self.v_head_dim,
            "kv_lora_rank": self.kv_lora_rank,
        }
        bad = [name for name, value in fields.items() if int(value) <= 0]
        if bad:
            raise ValueError(f"MLAConfig fields must be positive: {bad}")
        if self.qk_rope_head_dim % 2 != 0:
            raise ValueError("qk_rope_head_dim must be even for rotary pairs")


@dataclass
class MLAWeights:
    q_proj: np.ndarray  # (hidden, heads * qk_head_dim)
    kv_a_proj: np.ndarray  # (hidden, kv_lora_rank + qk_rope_head_dim)
    kv_norm: np.ndarray  # (kv_lora_rank,)
    kv_b_proj: np.ndarray  # (kv_lora_rank, heads * (qk_nope + v))
    o_proj: np.ndarray  # (heads * v, hidden)

    @classmethod
    def random(cls, cfg: MLAConfig, seed: int = 0) -> "MLAWeights":
        """Deterministic small-scale weights for tests and self-checks."""
        rng = np.random.default_rng(seed)
        h, heads = cfg.hidden_size, cfg.num_heads
        rope = cfg.qk_rope_head_dim
        rank = cfg.kv_lora_rank

        def mat(rows: int, cols: int) -> np.ndarray:
            return rng.standard_normal((rows, cols)) / math.sqrt(rows)

        return cls(
            q_proj=mat(h, heads * cfg.qk_head_dim),
            kv_a_proj=mat(h, rank + rope),
            kv_norm=np.ones(rank, dtype=np.float64),
            kv_b_proj=mat(rank, heads * (cfg.qk_nope_head_dim + cfg.v_head_dim)),
            o_proj=mat(heads * cfg.v_head_dim, h),
        )

    def check(self, cfg: MLAConfig) -> None:
        h, heads = cfg.hidden_size, cfg.num_heads
        expected = {
            "q_proj": (h, heads * cfg.qk_head_dim),
            "kv_a_proj": (h, cfg.kv_lora_rank + cfg.qk_rope_head_dim),
            "kv_norm": (cfg.kv_lora_rank,),
            "kv_b_proj": (
                cfg.kv_lora_rank,
                heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            ),
            "o_proj": (heads * cfg.v_head_dim, h),
        }
        for name, shape in expected.items():
            got = getattr(self, name).shape
            if tuple(got) != tuple(shape):
                raise ValueError(f"{name} has shape {got}, expected {shape}")


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm over the last axis (no mean subtraction, no bias)."""
    x = np.asarray(x, dtype=np.float64)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * weight


def apply_rope(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Rotary position embedding, llama/DeepSeek half-split convention.

    ``x`` is ``(..., positions, head_dim)`` with an even ``head_dim``. The first
    and second halves of the head dimension are the rotary pair.
    """
    x = np.asarray(x, dtype=np.float64)
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError("RoPE head_dim must be even")
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    if pos.size != x.shape[-2]:
        raise ValueError(
            f"positions length {pos.size} does not match sequence {x.shape[-2]}"
        )
    half = d // 2
    freq = 1.0 / (theta ** (np.arange(half, dtype=np.float64) / half))
    angles = pos[:, None] * freq[None, :]
    lead = x.shape[:-2]
    seq = x.shape[-2]
    flat = x.reshape(-1, seq, d)
    cos = np.cos(angles)[None, :, :]  # (1, T, half) broadcasts over heads
    sin = np.sin(angles)[None, :, :]
    x1, x2 = flat[..., :half], flat[..., half:]
    out = np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return out.reshape(*lead, seq, d)


@dataclass
class MLACache:
    """Compressed decode state: normalised latent plus roped positional key."""

    latent: np.ndarray  # (batch, tokens, kv_lora_rank)
    k_pe: np.ndarray  # (batch, tokens, qk_rope_head_dim)

    @property
    def length(self) -> int:
        return int(self.latent.shape[1])

    @classmethod
    def empty(cls, batch: int, cfg: MLAConfig) -> "MLACache":
        return cls(
            latent=np.zeros((batch, 0, cfg.kv_lora_rank), dtype=np.float64),
            k_pe=np.zeros((batch, 0, cfg.qk_rope_head_dim), dtype=np.float64),
        )


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def mla_forward(
    x: np.ndarray,
    cfg: MLAConfig,
    weights: MLAWeights,
    *,
    positions: np.ndarray | None = None,
    cache: MLACache | None = None,
    causal: bool = True,
) -> tuple[np.ndarray, MLACache]:
    """Run MLA attention over ``x`` (batch, seq, hidden).

    Returns the attention output and the updated compressed cache.
    """
    cfg.validate()
    weights.check(cfg)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"x must be (batch, seq, hidden), got {x.shape}")
    batch, seq, hidden = x.shape
    if hidden != cfg.hidden_size:
        raise ValueError(f"hidden {hidden} != config {cfg.hidden_size}")
    if seq == 0:
        raise ValueError("sequence must be non-empty")

    heads = cfg.num_heads
    nope = cfg.qk_nope_head_dim
    rope_dim = cfg.qk_rope_head_dim
    vdim = cfg.v_head_dim
    rank = cfg.kv_lora_rank

    if cache is None:
        cache = MLACache.empty(batch, cfg)
    if cache.latent.shape[0] != batch:
        raise ValueError("cache batch does not match input batch")
    offset = cache.length
    if positions is None:
        positions = np.arange(offset, offset + seq, dtype=np.int64)

    # 1. Compressed latent + decoupled positional key.
    kv_a = x @ weights.kv_a_proj  # (B, S, rank + rope)
    latent_raw = kv_a[..., :rank]
    k_pe_new = kv_a[..., rank:]

    # 2. RMS-normalise the latent, then expand to K_nope / V.
    latent = rms_norm(latent_raw, weights.kv_norm, cfg.rms_eps)
    # kv_b_proj is laid out per head as [k_nope | v] (HF/DeepSeek convention).
    kv = (latent @ weights.kv_b_proj).reshape(batch, seq, heads, nope + vdim)
    k_nope = kv[..., :nope]
    v = kv[..., nope:]

    # 3. Queries, with RoPE only on the rope slice. Move heads to an explicit
    #    axis so RoPE always sees the sequence on axis -2.
    q = (x @ weights.q_proj).reshape(batch, seq, heads, cfg.qk_head_dim)
    q_nope = q[..., :nope].transpose(0, 2, 1, 3)  # (B, heads, S, nope)
    q_pe = q[..., nope:].transpose(0, 2, 1, 3)  # (B, heads, S, rope)
    q_pe = apply_rope(q_pe, positions, cfg.rope_theta)
    k_pe_new = apply_rope(k_pe_new, positions, cfg.rope_theta)  # (B, S, rope)

    # 4. Extend the compressed cache and rebuild keys over the visible history.
    hist_latent = np.concatenate([cache.latent, latent], axis=1)
    hist_k_pe = np.concatenate([cache.k_pe, k_pe_new], axis=1)
    total = hist_latent.shape[1]
    kv_hist = (hist_latent @ weights.kv_b_proj).reshape(
        batch, total, heads, nope + vdim
    )
    k_nope_all = kv_hist[..., :nope].transpose(0, 2, 1, 3)  # (B,H,total,nope)
    v_all = kv_hist[..., nope:].transpose(0, 2, 1, 3)  # (B,H,total,vdim)
    k_pe_heads = np.repeat(hist_k_pe[:, :, None, :], heads, axis=2)
    k_pe_heads = k_pe_heads.transpose(0, 2, 1, 3)  # (B, heads, total, rope)

    scores = (
        np.einsum("bhqd,bhkd->bhqk", q_nope, k_nope_all)
        + np.einsum("bhqd,bhkd->bhqk", q_pe, k_pe_heads)
    ) * cfg.scale  # (B, heads, seq, total)

    if causal:
        query_positions = np.arange(offset, offset + seq)
        key_positions = np.arange(total)
        allowed = key_positions[None, :] <= query_positions[:, None]  # (seq, total)
        scores = np.where(allowed[None, None, :, :], scores, -np.inf)

    attn = _softmax(scores)  # (B, heads, seq, total)
    ctx = np.einsum("bhqk,bhkd->bhqd", attn, v_all)  # (B, heads, seq, vdim)
    ctx = ctx.transpose(0, 2, 1, 3).reshape(batch, seq, heads * vdim)
    out = ctx @ weights.o_proj
    return out, MLACache(latent=hist_latent, k_pe=hist_k_pe)


def mla_decode_step(
    x: np.ndarray,
    cfg: MLAConfig,
    weights: MLAWeights,
    cache: MLACache,
    *,
    position: int | None = None,
) -> tuple[np.ndarray, MLACache]:
    """Single-token decode against the compressed cache."""
    if x.shape[1] != 1:
        raise ValueError("mla_decode_step expects exactly one token")
    if position is None:
        position = cache.length
    return mla_forward(
        x,
        cfg,
        weights,
        positions=np.asarray([position], dtype=np.int64),
        cache=cache,
        causal=False,
    )


def self_check() -> None:
    cfg = MLAConfig(
        hidden_size=16,
        num_heads=2,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        kv_lora_rank=8,
    )
    weights = MLAWeights.random(cfg, seed=7)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 5, cfg.hidden_size))
    out, cache = mla_forward(x, cfg, weights)
    assert out.shape == (2, 5, cfg.hidden_size), out.shape
    assert cache.latent.shape == (2, 5, cfg.kv_lora_rank), cache.latent.shape
    assert np.isfinite(out).all()

    # Decoding token-by-token must reproduce the last prefill output.
    step_cache = MLACache.empty(2, cfg)
    step_out = None
    for t in range(x.shape[1]):
        step_out, step_cache = mla_decode_step(
            x[:, t : t + 1], cfg, weights, step_cache, position=t
        )
    err = float(np.max(np.abs(step_out[:, 0] - out[:, -1])))
    assert err < 1e-9, err
    print("ATLAS-388 PASS")


if __name__ == "__main__":
    self_check()
    sys.exit(0)
