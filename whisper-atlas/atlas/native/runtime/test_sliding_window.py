"""Tests for sliding-window attention mask & ring-buffer KV indexer (ATLAS3-050)."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sliding_window as sw  # noqa: E402


def test_allowed_key_positions_and_bounds():
    assert sw.allowed_key_positions(0, 4) == [0]
    assert sw.allowed_key_positions(3, 4) == [0, 1, 2, 3]
    assert sw.allowed_key_positions(4, 4) == [1, 2, 3, 4]
    assert sw.allowed_key_positions(6, 2) == [5, 6]
    assert sw.allowed_key_positions(3, None) == [0, 1, 2, 3]

    # sinks always allowed plus recent ring span (window - sink)
    assert sw.allowed_key_positions(5, 4, sink_tokens=1) == [0, 3, 4, 5]
    assert sw.window_bounds(5, 4, sink_tokens=1) == (3, 5)
    assert sw.window_bounds(2, 4, sink_tokens=1) == (1, 2)
    assert sw.window_bounds(3, None) == (0, 3)
    # sink consumes the whole window -> no non-sink range
    assert sw.window_bounds(5, 2, sink_tokens=2) == (2, 1)
    assert sw.allowed_key_positions(5, 2, sink_tokens=2) == [0, 1]

    for args in ((-1, 4), (0, 0), (0, -3), (0, 4, -1), (0, 4, 5), (0, None, 2)):
        with pytest.raises(sw.SlidingWindowError):
            sw.allowed_key_positions(*args) if len(args) == 3 else sw.allowed_key_positions(
                args[0], args[1], args[2] if len(args) > 2 else 0)
    with pytest.raises(sw.SlidingWindowError):
        sw.window_bounds(0, 3, sink_tokens=4)


def test_attention_mask_shape_causal_and_sliding():
    mask = sw.build_attention_mask(4, window_size=2)
    assert len(mask) == 4 and all(len(r) == 4 for r in mask)
    assert mask[0] == [True, False, False, False]
    assert mask[1] == [True, True, False, False]
    assert mask[2] == [False, True, True, False]
    assert mask[3] == [False, False, True, True]

    full = sw.build_attention_mask(3, None)
    assert full == [[True, False, False], [True, True, False], [True, True, True]]

    with_sinks = sw.build_attention_mask(4, 4, sink_tokens=1)
    # query 3: sink 0 + ring span 3 -> positions 0,1,2,3
    assert with_sinks[3] == [True, True, True, True]

    with_sink_long = sw.build_attention_mask(2, 4, query_offset=4, sink_tokens=1)
    assert len(with_sink_long) == 2 and len(with_sink_long[0]) == 6
    # q=4 allowed: 0,2,3,4 ; q=5 allowed: 0,3,4,5
    assert with_sink_long[0] == [True, False, True, True, True, False]
    assert with_sink_long[1] == [True, False, False, True, True, True]

    decode = sw.build_attention_mask(1, 2, query_offset=3)
    assert decode == [[False, False, True, True]]

    with pytest.raises(sw.SlidingWindowError):
        sw.build_attention_mask(0, 2)
    with pytest.raises(sw.SlidingWindowError):
        sw.build_attention_mask(2, 2, query_offset=-1)


def test_mask_to_additive_bias_and_attention_weights():
    mask = sw.build_attention_mask(4, 2)
    bias = sw.mask_to_additive_bias(mask)
    assert bias[3] == [float("-inf"), float("-inf"), 0.0, 0.0]
    assert bias[0] == [0.0, float("-inf"), float("-inf"), float("-inf")]
    assert sw.mask_to_additive_bias([]) == []

    # Uniform attention over allowed keys: query 3 attends exactly {2, 3}.
    scores = [0.0, 0.0, 0.0, 0.0]
    masked = [s + b for s, b in zip(scores, bias[3])]
    finite = [m for m in masked if math.isfinite(m)]
    exps = [math.exp(m) for m in finite]
    total = sum(exps)
    weights = [e / total for e in exps]
    assert weights == [0.5, 0.5]

    with pytest.raises(sw.SlidingWindowError):
        sw.mask_to_additive_bias([[True, False], [True]])


def test_interleaved_layer_windows():
    assert sw.interleaved_layer_windows(3, 4096) == (4096, 4096, 4096)
    assert sw.interleaved_layer_windows(4, 4096, full_every=2) == (4096, None, 4096, None)
    assert sw.interleaved_layer_windows(3, 4096, full_attention_layers=[0]) == (
        None, 4096, 4096)
    assert sw.interleaved_layer_windows(4, 32, full_attention_layers=[0], full_every=2) == (
        None, None, 32, None)
    assert sw.interleaved_layer_windows(2, None) == (None, None)
    for bad in (0, -1):
        with pytest.raises(sw.SlidingWindowError):
            sw.interleaved_layer_windows(bad, 32)
    with pytest.raises(sw.SlidingWindowError):
        sw.interleaved_layer_windows(3, 32, full_attention_layers=[3])
    with pytest.raises(sw.SlidingWindowError):
        sw.interleaved_layer_windows(3, 32, full_every=0)


def test_ring_cache_slot_math_and_eviction():
    cache = sw.RingKVCache(window_size=4, sink_tokens=1)
    assert cache.capacity == 4
    # positions 0 (sink), 1,2,3 fill all slots
    slots = [cache.write(p, key=f"k{p}", value=f"v{p}") for p in range(4)]
    assert slots == [0, 1, 2, 3]
    assert cache.evictions == 0
    # position 4 overwrites slot 1 (evicts token 1)
    assert cache.slot_for_position(4) == 1
    assert cache.write(4, "k4", "v4") == 1
    assert cache.evictions == 1
    assert cache.position_at_slot(1) == 4
    assert cache.read(1) == (4, "k4", "v4")
    assert cache.write(5, "k5", "v5") == 2
    assert cache.write(6, "k6", "v6") == 3
    assert cache.write(7, "k7", "v7") == 1  # wraps again
    assert cache.position_at_slot(0) == 0  # sink never evicted
    assert cache.evictions == 4

    # Query at 7 with W=4, S=1: sink 0 + recent 5,6,7
    assert cache.valid_positions(7) == [0, 5, 6, 7]
    pairs = cache.slots_for_query(7)
    assert pairs == [(0, 0), (5, 2), (6, 3), (7, 1)]
    for pos, slot in pairs:
        assert cache.position_at_slot(slot) == pos
    # Position 4 was evicted when position 7 wrapped into slot 1.
    assert cache.valid_positions(6) == [0, 5, 6]

    # Strictly increasing writes only
    with pytest.raises(sw.SlidingWindowError):
        cache.write(7)
    with pytest.raises(sw.SlidingWindowError):
        cache.write(9)
    with pytest.raises(sw.SlidingWindowError):
        cache.write(-1)
    with pytest.raises(sw.SlidingWindowError):
        cache.valid_positions(99)
    with pytest.raises(sw.SlidingWindowError):
        cache.read(4)

    cache.reset()
    assert cache.next_position == 0 and cache.evictions == 0
    assert cache.position_at_slot(0) == -1


def test_ring_cache_without_sinks_and_full_window():
    cache = sw.RingKVCache(window_size=3)
    for p in range(6):
        assert cache.write(p, key=p) == p % 3
    assert cache.position_at_slot(0) == 3
    assert cache.position_at_slot(1) == 4
    assert cache.position_at_slot(2) == 5
    assert cache.valid_positions(5) == [3, 4, 5]
    assert cache.slots_for_query(5) == [(3, 0), (4, 1), (5, 2)]
    assert cache.evictions == 3

    full = sw.RingKVCache(window_size=None)
    for p in range(5):
        assert full.write(p, key=p * 10, value=p) == p
    assert full.valid_positions(4) == [0, 1, 2, 3, 4]
    assert full.slots_for_query(3) == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert full.read(2) == (2, 20, 2)
    full.reset()
    assert full.next_position == 0 and full._positions == []
    with pytest.raises(sw.SlidingWindowError):
        sw.RingKVCache(window_size=None, sink_tokens=1)
    with pytest.raises(sw.SlidingWindowError):
        sw.RingKVCache(window_size=2, sink_tokens=3)


def test_sink_only_window_and_invalid_writes():
    cache = sw.RingKVCache(window_size=2, sink_tokens=2)
    assert cache.write(0, "a") == 0
    assert cache.write(1, "b") == 1
    with pytest.raises(sw.SlidingWindowError):
        cache.write(2, "c")  # no ring slot available
    assert cache.valid_positions(1) == [0, 1]
    assert sw.allowed_key_positions(5, 2, sink_tokens=2) == [0, 1]


def test_sliding_window_indexer_multilayer():
    indexer = sw.SlidingWindowIndexer((2, None, 4), sink_tokens=0)
    assert indexer.num_layers == 3
    assert indexer.write_token(0, ["k0a", "k0b", "k0c"], ["v0a", "v0b", "v0c"]) == [0, 0, 0]
    slots = indexer.write_token(1, ["k1a", "k1b", "k1c"], ["v1a", "v1b", "v1c"])
    assert slots == [1, 1, 1]
    for pos in range(2, 5):
        indexer.write_token(pos, [f"k{pos}a", f"k{pos}b", f"k{pos}c"],
                            [None, None, None])
    assert indexer.valid_positions(0, 4) == [3, 4]
    assert indexer.valid_positions(1, 4) == [0, 1, 2, 3, 4]
    assert indexer.valid_positions(2, 4) == [1, 2, 3, 4]
    assert indexer.slots_for_query(0, 4) == [(3, 1), (4, 0)]
    assert indexer.slots_for_query(2, 4) == [(1, 1), (2, 2), (3, 3), (4, 0)]

    mask0 = indexer.mask_for_layer(0, 5)
    assert mask0 == sw.build_attention_mask(5, 2)
    mask1 = indexer.mask_for_layer(1, 5)
    assert mask1 == sw.build_attention_mask(5, None)
    bias = indexer.layer_bias(2, 3, query_offset=2)
    neg = float("-inf")
    assert bias[0] == [0.0, 0.0, 0.0, neg, neg]  # q=2, window 4
    assert bias[1] == [0.0, 0.0, 0.0, 0.0, neg]  # q=3
    assert bias[2] == [neg, 0.0, 0.0, 0.0, 0.0]  # q=4, window 4 excludes key 0

    with pytest.raises(sw.SlidingWindowError):
        indexer.write_token(5, ["a", "b"], ["c", "d"])
    with pytest.raises(sw.SlidingWindowError):
        indexer.write(3, 0)
    with pytest.raises(sw.SlidingWindowError):
        indexer.write(-1, 0)
    with pytest.raises(sw.SlidingWindowError):
        sw.SlidingWindowIndexer(())

    stats = indexer.stats()
    assert stats["num_layers"] == 3 and stats["sink_tokens"] == 0
    assert stats["layers"][1]["window"] is None
    assert stats["layers"][0]["window"] == 2
    indexer.reset(layer=0)
    assert indexer._cache(0).next_position == 0
    indexer.reset()
    assert all(c.next_position == 0 for c in indexer.caches)
