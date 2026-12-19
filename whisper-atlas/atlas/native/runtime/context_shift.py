"""Context shift with attention-sink retention for the native KV cache (ATLAS3-076).

When the context window is full, the cache keeps the first ``n_keep`` tokens
(the attention sinks) and the most recent tokens, and drops a block of
``n_discard`` tokens just after the sinks. The surviving keys are then moved
to their new positions.

Keys are cached after rotary position embedding (RoPE). Moving a key from
position ``p`` to ``p - d`` is a rotation by ``-d`` positions, and rotations
compose, so re-rotating the cached key by the shift delta gives exactly the
key that would have been computed at the new position. The tests check this
identity against a fresh RoPE computation.

RoPE uses the NeoX half-split layout: dimension pairs are ``(i, i + dim/2)``
with frequencies ``base ** (-2i/dim)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

DEFAULT_ROPE_BASE = 10000.0


class ContextError(ValueError):
    """Raised for invalid window sizes or inputs."""


def rope_angles(positions: np.ndarray, dim: int, base: float = DEFAULT_ROPE_BASE) -> np.ndarray:
    """Angles of shape (len(positions), dim // 2)."""
    if dim % 2:
        raise ContextError("RoPE dimension must be even")
    inv = base ** (-np.arange(0, dim, 2, dtype=np.float64)[: dim // 2] / dim)
    return np.asarray(positions, dtype=np.float64)[:, None] * inv[None, :]


def apply_rope(x: np.ndarray, positions: Sequence[int], base: float = DEFAULT_ROPE_BASE) -> np.ndarray:
    """Rotate ``x`` of shape (n, heads, dim) by per-row positions (NeoX layout)."""
    xv = np.asarray(x, dtype=np.float64)
    if xv.ndim != 3:
        raise ContextError("x must have shape (n, heads, dim)")
    n, _, dim = xv.shape
    pos = np.asarray(positions, dtype=np.float64)
    if pos.shape != (n,):
        raise ContextError("one position per row is required")
    ang = rope_angles(pos, dim, base)                # (n, dim/2)
    cos = np.cos(ang)[:, None, :]
    sin = np.sin(ang)[:, None, :]
    x1 = xv[..., : dim // 2]
    x2 = xv[..., dim // 2:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


@dataclass
class ContextWindow:
    n_ctx: int
    n_keep: int
    heads: int
    dim: int
    rope_base: float = DEFAULT_ROPE_BASE
    keys: np.ndarray = field(init=False)
    values: np.ndarray = field(init=False)
    tokens: list[int] = field(init=False)
    shifts: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.n_ctx < 2:
            raise ContextError("n_ctx must be at least 2")
        if not 0 <= self.n_keep < self.n_ctx:
            raise ContextError("n_keep must be in [0, n_ctx)")
        if self.dim % 2:
            raise ContextError("head dimension must be even")
        self.keys = np.zeros((self.n_ctx, self.heads, self.dim), dtype=np.float32)
        self.values = np.zeros((self.n_ctx, self.heads, self.dim), dtype=np.float32)
        self.tokens = []

    @property
    def length(self) -> int:
        return len(self.tokens)

    def append(self, token: int, key: np.ndarray, value: np.ndarray) -> None:
        """Add one token. ``key`` is the un-rotated key; it is rotated at its position."""
        if key.shape != (self.heads, self.dim) or value.shape != (self.heads, self.dim):
            raise ContextError("key and value must have shape (heads, dim)")
        if self.length == self.n_ctx:
            self.shift()
        pos = self.length
        rotated = apply_rope(key[None, ...], [pos], self.rope_base)[0]
        self.keys[pos] = rotated.astype(np.float32)
        self.values[pos] = value.astype(np.float32)
        self.tokens.append(int(token))

    def discard_size(self) -> int:
        """How many tokens a shift drops: half of the non-sink tokens, at least one."""
        non_sink = self.length - self.n_keep
        return max(1, non_sink // 2)

    def shift(self) -> int:
        """Drop the middle block and re-rotate the survivors. Returns tokens dropped."""
        if self.length == 0:
            raise ContextError("nothing to shift")
        n_discard = self.discard_size()
        if self.n_keep + n_discard > self.length:
            raise ContextError("nothing available to discard")
        start = self.n_keep
        cut = start + n_discard
        survivors = self.length - cut
        if survivors > 0:
            # Move the surviving slots down, then re-rotate their keys by -n_discard.
            moved_keys = self.keys[cut:cut + survivors].copy()
            moved_values = self.values[cut:cut + survivors].copy()
            self.values[start:start + survivors] = moved_values
            # A key already at position p moves to p - n_discard: rotate by -n_discard.
            self.keys[start:start + survivors] = apply_rope(
                moved_keys, [-n_discard] * survivors, self.rope_base).astype(np.float32)
        del self.tokens[start:cut]
        self.shifts += 1
        return n_discard

    def active_keys(self) -> np.ndarray:
        return self.keys[: self.length]

    def active_values(self) -> np.ndarray:
        return self.values[: self.length]
