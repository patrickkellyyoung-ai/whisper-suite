"""Sliding-window attention mask & ring-buffer KV indexer (ATLAS3-050).

Pillar 2 of Whisper ATLAS v3.0 Zero-Wrapper: GPU-resident transformer forward.

Mistral-style sliding-window attention and Gemma-style interleaved sliding/full
layers share one layout here:

  * W total cache slots per sliding layer. The first ``sink_tokens`` slots
    permanently hold token positions ``0..S-1`` (attention sinks, StreamingLLM
    style); the remaining ``W - S`` slots are a ring buffer for the most recent
    non-sink tokens. A query at absolute position ``p`` attends sinks
    ``j < S`` and non-sink keys with ``p - j < W - S``, always causally.
  * Full-attention layers (window ``None``) grow linearly and attend all keys.

Pure-Python mask and slot math mirrors the WGSL/CUDA kernels so the GPU indexer
can be validated numerically on the CPU. ``SlidingWindowIndexer`` keeps one
ring-buffer cache per layer and reports the physical slots each query must
read. A passing self-test prints ATLAS3_050_OK.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PASS_TOKEN = "ATLAS3_050_OK"


class SlidingWindowError(ValueError):
    """Raised for invalid window/sink configuration or cache misuse."""


def _validate_window(window_size: Optional[int], sink_tokens: int) -> None:
    if sink_tokens < 0:
        raise SlidingWindowError(f"sink_tokens must be >= 0, got {sink_tokens}")
    if window_size is None:
        if sink_tokens != 0:
            raise SlidingWindowError("sink_tokens require a finite window_size")
        return
    if not isinstance(window_size, int) or window_size <= 0:
        raise SlidingWindowError(f"window_size must be a positive int, got {window_size!r}")
    if sink_tokens > window_size:
        raise SlidingWindowError(
            f"sink_tokens ({sink_tokens}) cannot exceed window_size ({window_size})")


def allowed_key_positions(query_pos: int, window_size: Optional[int],
                          sink_tokens: int = 0) -> List[int]:
    """Absolute key positions a query at ``query_pos`` is allowed to attend."""
    if not isinstance(query_pos, int) or query_pos < 0:
        raise SlidingWindowError(f"query_pos must be a non-negative int, got {query_pos!r}")
    _validate_window(window_size, sink_tokens)
    if window_size is None:
        return list(range(query_pos + 1))
    allowed: List[int] = []
    if sink_tokens:
        allowed.extend(range(min(sink_tokens, query_pos + 1)))
    ring_span = window_size - sink_tokens
    if ring_span > 0:
        lo = max(sink_tokens, query_pos - ring_span + 1)
        allowed.extend(range(lo, query_pos + 1))
    return allowed


def window_bounds(query_pos: int, window_size: Optional[int],
                  sink_tokens: int = 0) -> Tuple[int, int]:
    """Inclusive (lo, hi) bounds of the contiguous non-sink window for a query."""
    if not isinstance(query_pos, int) or query_pos < 0:
        raise SlidingWindowError("query_pos must be a non-negative int")
    _validate_window(window_size, sink_tokens)
    if window_size is None:
        return 0, query_pos
    ring_span = window_size - sink_tokens
    if ring_span <= 0:
        return sink_tokens, sink_tokens - 1  # empty range
    lo = max(sink_tokens, query_pos - ring_span + 1)
    return lo, query_pos


def build_attention_mask(
    seq_len: int,
    window_size: Optional[int],
    *,
    query_offset: int = 0,
    sink_tokens: int = 0,
) -> List[List[bool]]:
    """Causal (optionally sliding-window) boolean mask, True = attend.

    Produces ``seq_len`` query rows over ``query_offset + seq_len`` key columns
    (keys for positions ``0 .. query_offset + seq_len - 1``). For prefill pass
    ``query_offset=0``; for decode of one token at position ``p`` pass
    ``seq_len=1, query_offset=p``.
    """
    if not isinstance(seq_len, int) or seq_len <= 0:
        raise SlidingWindowError(f"seq_len must be a positive int, got {seq_len!r}")
    if not isinstance(query_offset, int) or query_offset < 0:
        raise SlidingWindowError(f"query_offset must be >= 0, got {query_offset!r}")
    _validate_window(window_size, sink_tokens)
    n_keys = query_offset + seq_len
    rows: List[List[bool]] = []
    for i in range(seq_len):
        q = query_offset + i
        allowed = set(allowed_key_positions(q, window_size, sink_tokens))
        rows.append([j in allowed for j in range(n_keys)])
    return rows


def mask_to_additive_bias(mask: Sequence[Sequence[bool]],
                          neg_inf: float = float("-inf")) -> List[List[float]]:
    """Convert a boolean allow-mask into an additive attention bias (0 / -inf)."""
    if not mask:
        return []
    width = len(mask[0])
    bias: List[List[float]] = []
    for row in mask:
        if len(row) != width:
            raise SlidingWindowError("mask rows must all have the same length")
        bias.append([0.0 if allowed else neg_inf for allowed in row])
    return bias


def interleaved_layer_windows(
    num_layers: int,
    window_size: Optional[int],
    *,
    full_attention_layers: Optional[Iterable[int]] = None,
    full_every: Optional[int] = None,
) -> Tuple[Optional[int], ...]:
    """Build per-layer window sizes (``None`` == full attention).

    ``full_attention_layers`` names zero-based layers that use full attention.
    ``full_every`` marks every Nth layer (1-indexed) as full, e.g. Gemma2's
    alternating pattern uses ``full_every=2``. Both may be combined.
    """
    if not isinstance(num_layers, int) or num_layers <= 0:
        raise SlidingWindowError("num_layers must be a positive int")
    if window_size is not None and (not isinstance(window_size, int) or window_size <= 0):
        raise SlidingWindowError("window_size must be positive or None")
    full = set(int(i) for i in (full_attention_layers or ()))
    for idx in full:
        if idx < 0 or idx >= num_layers:
            raise SlidingWindowError(f"full attention layer {idx} out of range")
    if full_every is not None:
        if not isinstance(full_every, int) or full_every <= 0:
            raise SlidingWindowError("full_every must be a positive int")
        for i in range(num_layers):
            if (i + 1) % full_every == 0:
                full.add(i)
    return tuple(None if i in full else window_size for i in range(num_layers))


class RingKVCache:
    """Slot metadata for one layer's ring-buffer (or full) KV cache."""

    def __init__(self, window_size: Optional[int], sink_tokens: int = 0):
        _validate_window(window_size, sink_tokens)
        self.window_size = window_size
        self.sink_tokens = sink_tokens
        self._positions: List[int] = []
        self._keys: List[Any] = []
        self._values: List[Any] = []
        self._next_position = 0
        self.evictions = 0
        if window_size is not None:
            self._positions = [-1] * window_size
            self._keys = [None] * window_size
            self._values = [None] * window_size

    @property
    def capacity(self) -> Optional[int]:
        return self.window_size

    @property
    def next_position(self) -> int:
        return self._next_position

    def slot_for_position(self, position: int) -> int:
        if not isinstance(position, int) or position < 0:
            raise SlidingWindowError(f"position must be a non-negative int, got {position!r}")
        if self.window_size is None:
            return position
        if position < self.sink_tokens:
            return position
        ring_span = self.window_size - self.sink_tokens
        if ring_span <= 0:
            raise SlidingWindowError("cache holds only sink tokens; no slot for this position")
        return self.sink_tokens + (position - self.sink_tokens) % ring_span

    def position_at_slot(self, slot: int) -> int:
        self._check_slot(slot)
        return self._positions[slot]

    def _check_slot(self, slot: int) -> None:
        if not isinstance(slot, int) or slot < 0 or slot >= len(self._positions):
            raise SlidingWindowError(f"slot {slot!r} out of range")

    def write(self, position: int, key: Any = None, value: Any = None) -> int:
        """Write a token's KV at ``position``; returns its physical slot.

        Positions must be written strictly in increasing order. The returned
        slot may overwrite an older token (eviction) in sliding layers.
        """
        if not isinstance(position, int) or position < 0:
            raise SlidingWindowError(f"position must be a non-negative int, got {position!r}")
        if position < self._next_position:
            raise SlidingWindowError(
                f"position {position} is behind next expected position {self._next_position}")
        if position > self._next_position:
            raise SlidingWindowError(
                f"cannot skip positions: wrote {position}, expected {self._next_position}")
        slot = self.slot_for_position(position)
        if self.window_size is None:
            while len(self._positions) <= slot:
                self._positions.append(-1)
                self._keys.append(None)
                self._values.append(None)
        old = self._positions[slot]
        if old >= 0 and old != position:
            self.evictions += 1
        self._positions[slot] = position
        self._keys[slot] = key
        self._values[slot] = value
        self._next_position = position + 1
        return slot

    def read(self, slot: int) -> Tuple[int, Any, Any]:
        self._check_slot(slot)
        return self._positions[slot], self._keys[slot], self._values[slot]

    def valid_positions(self, query_pos: int) -> List[int]:
        """Cached positions present and allowed for a query at ``query_pos``."""
        if not isinstance(query_pos, int) or query_pos < 0:
            raise SlidingWindowError("query_pos must be a non-negative int")
        if query_pos >= self._next_position:
            raise SlidingWindowError(
                f"query position {query_pos} has not been written (next={self._next_position})")
        out: List[int] = []
        for pos in allowed_key_positions(query_pos, self.window_size, self.sink_tokens):
            if self.window_size is None:
                if pos < len(self._positions) and self._positions[pos] == pos:
                    out.append(pos)
            else:
                slot = self.slot_for_position(pos)
                if self._positions[slot] == pos:
                    out.append(pos)
        return out

    def slots_for_query(self, query_pos: int) -> List[Tuple[int, int]]:
        """Ordered ``(position, physical_slot)`` pairs a query must attend."""
        return [(pos, self.slot_for_position(pos))
                for pos in self.valid_positions(query_pos)]

    def reset(self) -> None:
        if self.window_size is None:
            self._positions = []
            self._keys = []
            self._values = []
        else:
            self._positions = [-1] * self.window_size
            self._keys = [None] * self.window_size
            self._values = [None] * self.window_size
        self._next_position = 0
        self.evictions = 0


class SlidingWindowIndexer:
    """Multi-layer KV indexer with per-layer sliding/full window configuration."""

    def __init__(self, layer_windows: Sequence[Optional[int]], sink_tokens: int = 0):
        if not layer_windows:
            raise SlidingWindowError("layer_windows must not be empty")
        for w in layer_windows:
            _validate_window(w, sink_tokens)
        self.layer_windows: Tuple[Optional[int], ...] = tuple(layer_windows)
        self.sink_tokens = sink_tokens
        self.caches: List[RingKVCache] = [
            RingKVCache(w, sink_tokens) for w in self.layer_windows
        ]

    @property
    def num_layers(self) -> int:
        return len(self.caches)

    def _cache(self, layer: int) -> RingKVCache:
        if not isinstance(layer, int) or layer < 0 or layer >= self.num_layers:
            raise SlidingWindowError(f"layer {layer!r} out of range")
        return self.caches[layer]

    def write(self, layer: int, position: int, key: Any = None, value: Any = None) -> int:
        return self._cache(layer).write(position, key, value)

    def write_token(self, position: int, keys: Sequence[Any], values: Sequence[Any]) -> List[int]:
        if len(keys) != self.num_layers or len(values) != self.num_layers:
            raise SlidingWindowError(
                f"expected {self.num_layers} keys/values, got {len(keys)}/{len(values)}")
        return [self.write(layer, position, keys[layer], values[layer])
                for layer in range(self.num_layers)]

    def slots_for_query(self, layer: int, query_pos: int) -> List[Tuple[int, int]]:
        return self._cache(layer).slots_for_query(query_pos)

    def valid_positions(self, layer: int, query_pos: int) -> List[int]:
        return self._cache(layer).valid_positions(query_pos)

    def mask_for_layer(self, layer: int, seq_len: int, query_offset: int = 0
                       ) -> List[List[bool]]:
        return build_attention_mask(seq_len, self.layer_windows[layer],
                                    query_offset=query_offset,
                                    sink_tokens=self.sink_tokens)

    def layer_bias(self, layer: int, seq_len: int, query_offset: int = 0
                   ) -> List[List[float]]:
        return mask_to_additive_bias(self.mask_for_layer(layer, seq_len, query_offset))

    def reset(self, layer: Optional[int] = None) -> None:
        if layer is None:
            for cache in self.caches:
                cache.reset()
        else:
            self._cache(layer).reset()

    def stats(self) -> Dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "sink_tokens": self.sink_tokens,
            "layers": [
                {
                    "window": w,
                    "next_position": c.next_position,
                    "evictions": c.evictions,
                    "capacity": c.capacity,
                }
                for w, c in zip(self.layer_windows, self.caches)
            ],
        }


def main() -> int:
    """Run the ATLAS3-050 test suite and print the pass token on success."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parent / "test_sliding_window.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    mask = build_attention_mask(4, window_size=2)
    assert mask[3] == [False, False, True, True]
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
