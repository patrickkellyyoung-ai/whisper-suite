"""Tests for context shift with attention-sink retention (ATLAS3-076)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import context_shift as cs  # noqa: E402


def rnd(seed, heads=2, dim=8):
    return np.random.default_rng(seed).standard_normal((heads, dim)).astype(np.float32)


def fill(win, n, seed0=0):
    raws = []
    for t in range(n):
        k = rnd(seed0 + t, win.heads, win.dim)
        v = rnd(1000 + seed0 + t, win.heads, win.dim)
        win.append(token=100 + t, key=k, value=v)
        raws.append((k, v))
    return raws


# ---- RoPE -----------------------------------------------------------------------

def test_rope_position_zero_is_identity():
    x = np.random.default_rng(1).standard_normal((3, 2, 8))
    np.testing.assert_allclose(cs.apply_rope(x, [0, 0, 0]), x, atol=1e-12)


def test_rope_preserves_norm_per_pair():
    x = np.random.default_rng(2).standard_normal((5, 2, 8))
    y = cs.apply_rope(x, [3, 7, 11, 19, 40])
    np.testing.assert_allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-10)


def test_rope_composes_additively():
    x = np.random.default_rng(3).standard_normal((1, 2, 16))
    once = cs.apply_rope(x, [30])
    twice = cs.apply_rope(cs.apply_rope(x, [12]), [18])
    np.testing.assert_allclose(once, twice, atol=1e-10)


def test_rope_negative_delta_undoes_positive():
    x = np.random.default_rng(4).standard_normal((1, 2, 8))
    back = cs.apply_rope(cs.apply_rope(x, [25]), [-25])
    np.testing.assert_allclose(back, x, atol=1e-10)


def test_rope_matches_manual_first_pair():
    # dim 2: one pair with frequency 1. Position p rotates (x1, x2) by angle p.
    x = np.array([[[1.0, 0.0]]])
    y = cs.apply_rope(x, [np.pi / 2])
    np.testing.assert_allclose(y[0, 0], [0.0, 1.0], atol=1e-12)


def test_rope_rejects_odd_dim():
    with pytest.raises(cs.ContextError):
        cs.rope_angles(np.array([1.0]), 7)


def test_rope_rejects_wrong_position_count():
    with pytest.raises(cs.ContextError, match="position"):
        cs.apply_rope(np.zeros((2, 1, 4)), [1])


def test_rope_rejects_wrong_rank():
    with pytest.raises(cs.ContextError, match="shape"):
        cs.apply_rope(np.zeros((2, 4)), [1, 2])


# ---- window construction ----------------------------------------------------------

def test_window_rejects_tiny_context():
    with pytest.raises(cs.ContextError):
        cs.ContextWindow(n_ctx=1, n_keep=0, heads=1, dim=4)


def test_window_rejects_keep_not_below_ctx():
    with pytest.raises(cs.ContextError):
        cs.ContextWindow(n_ctx=8, n_keep=8, heads=1, dim=4)


def test_window_rejects_odd_head_dim():
    with pytest.raises(cs.ContextError):
        cs.ContextWindow(n_ctx=8, n_keep=2, heads=1, dim=5)


def test_append_rejects_bad_shape():
    win = cs.ContextWindow(n_ctx=8, n_keep=2, heads=2, dim=8)
    with pytest.raises(cs.ContextError):
        win.append(1, np.zeros((2, 4)), np.zeros((2, 8)))


# ---- appending before the window is full ------------------------------------------

def test_append_stores_keys_rotated_at_their_position():
    win = cs.ContextWindow(n_ctx=16, n_keep=2, heads=2, dim=8)
    raws = fill(win, 5)
    for pos, (raw, _) in enumerate(raws):
        expect = cs.apply_rope(raw[None], [pos])[0]
        np.testing.assert_allclose(win.keys[pos], expect, atol=1e-5)


def test_values_are_stored_unrotated():
    win = cs.ContextWindow(n_ctx=16, n_keep=2, heads=2, dim=8)
    raws = fill(win, 4)
    for pos, (_, v) in enumerate(raws):
        np.testing.assert_array_equal(win.values[pos], v)


def test_length_and_tokens_track_appends():
    win = cs.ContextWindow(n_ctx=16, n_keep=2, heads=2, dim=8)
    fill(win, 3)
    assert win.length == 3
    assert win.tokens == [100, 101, 102]
    assert win.shifts == 0


# ---- shifting when full ------------------------------------------------------------

def test_full_window_triggers_shift_on_next_append():
    win = cs.ContextWindow(n_ctx=8, n_keep=2, heads=2, dim=8)
    fill(win, 8)
    assert win.length == 8
    fill(win, 1, seed0=50)
    assert win.shifts == 1
    assert win.length < 8


def test_sink_tokens_are_never_evicted():
    win = cs.ContextWindow(n_ctx=8, n_keep=2, heads=2, dim=8)
    fill(win, 8)
    win.append(999, rnd(77), rnd(78))
    assert win.tokens[:2] == [100, 101]


def test_discard_size_is_half_of_non_sink_tokens():
    win = cs.ContextWindow(n_ctx=10, n_keep=2, heads=1, dim=4)
    for t in range(10):
        win.append(t, rnd(t, 1, 4), rnd(t, 1, 4))
    assert win.discard_size() == 4          # (10 - 2) // 2


def test_surviving_recent_tokens_keep_order():
    win = cs.ContextWindow(n_ctx=8, n_keep=2, heads=2, dim=8)
    fill(win, 8)
    dropped = win.shift()
    assert dropped == 3
    # Tokens 102, 103, 104 form the dropped block; sinks 100, 101 stay.
    assert win.tokens == [100, 101, 105, 106, 107]


def test_shifted_keys_equal_fresh_rope_at_new_positions():
    """Core numerical check: a re-rotated cached key equals a key computed fresh."""
    win = cs.ContextWindow(n_ctx=12, n_keep=2, heads=2, dim=8)
    raws = fill(win, 12)
    win.shift()
    n_discard = 5
    for new_pos in range(2, win.length):
        old_pos = new_pos + n_discard
        raw_k = raws[old_pos][0]
        fresh = cs.apply_rope(raw_k[None], [new_pos])[0]
        np.testing.assert_allclose(win.keys[new_pos], fresh, atol=1e-4)


def test_sinks_keep_their_original_keys():
    win = cs.ContextWindow(n_ctx=12, n_keep=2, heads=2, dim=8)
    raws = fill(win, 12)
    win.shift()
    for pos in range(2):
        np.testing.assert_allclose(win.keys[pos], cs.apply_rope(raws[pos][0][None], [pos])[0],
                                   atol=1e-5)


def test_values_move_with_their_tokens():
    win = cs.ContextWindow(n_ctx=12, n_keep=2, heads=2, dim=8)
    raws = fill(win, 12)
    win.shift()
    for new_pos in range(2, win.length):
        old_pos = new_pos + 5
        np.testing.assert_array_equal(win.values[new_pos], raws[old_pos][1])


def test_attention_output_matches_fresh_cache_for_kept_context():
    """Attention over the shifted cache equals attention over a cache built fresh
    from the same kept tokens at their new positions."""
    heads, dim = 2, 8
    win = cs.ContextWindow(n_ctx=10, n_keep=2, heads=heads, dim=dim)
    raws = fill(win, 10)
    win.shift()
    n = win.length
    q = np.random.default_rng(9).standard_normal((heads, dim))
    kept_positions = list(range(n))
    fresh_keys = np.stack([cs.apply_rope(raws[p + (0 if p < 2 else 4)][0][None],
                                         [p])[0] for p in kept_positions])
    fresh_vals = np.stack([raws[p + (0 if p < 2 else 4)][1] for p in kept_positions])
    def attn(keys, vals):
        s = np.einsum("hd,nhd->hn", q, keys) / np.sqrt(dim)
        w = np.exp(s - s.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("hn,nhd->hd", w, vals)
    np.testing.assert_allclose(attn(win.active_keys(), win.active_values()),
                               attn(fresh_keys, fresh_vals), atol=1e-4)


def test_repeated_shifts_keep_positions_consistent():
    win = cs.ContextWindow(n_ctx=8, n_keep=1, heads=1, dim=4)
    for t in range(40):
        win.append(t, rnd(t, 1, 4), rnd(t, 1, 4))
    assert win.shifts > 1
    assert win.length <= 8
    assert win.tokens[0] == 0


def test_shift_on_empty_window_rejected():
    win = cs.ContextWindow(n_ctx=8, n_keep=2, heads=1, dim=4)
    with pytest.raises(cs.ContextError, match="nothing"):
        win.shift()


def test_shift_drops_exact_block_between_sinks_and_recent():
    win = cs.ContextWindow(n_ctx=6, n_keep=2, heads=1, dim=4)
    for t in range(6):
        win.append(t, rnd(t, 1, 4), rnd(t, 1, 4))
    dropped = win.shift()           # (6 - 2) // 2 = 2 tokens: 2 and 3
    assert dropped == 2
    assert win.tokens == [0, 1, 4, 5]
    assert win.length == 4


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-076-R2 PASS")
    raise SystemExit(code)
