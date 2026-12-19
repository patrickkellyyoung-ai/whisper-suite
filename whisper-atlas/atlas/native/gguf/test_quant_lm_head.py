"""Tests for the quantised LM head with top-k pre-filter (ATLAS3-026)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import quant_lm_head as lm  # noqa: E402


def dense_case(vocab=50, dim=64, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((vocab, dim)).astype(np.float32) * 0.1
    h = rng.standard_normal(dim).astype(np.float32)
    return w, h


def dequant_dense(head):
    return (head._scales[:, :, None] * head._quants.astype(np.float32)).reshape(head.vocab, head.dim)


# ---- construction ------------------------------------------------------------

def test_dim_must_be_multiple_of_32():
    with pytest.raises(lm.LMHeadError, match="multiple of 32"):
        lm.QuantLMHead(np.zeros(4, np.float32), np.zeros(40, np.int8), vocab=2, dim=20)


def test_vocab_must_be_positive():
    with pytest.raises(lm.LMHeadError):
        lm.QuantLMHead(np.zeros(0, np.float32), np.zeros(0, np.int8), vocab=0, dim=32)


def test_scales_size_is_checked():
    with pytest.raises(lm.LMHeadError, match="scales"):
        lm.QuantLMHead(np.zeros(3, np.float32), np.zeros(64, np.int8), vocab=2, dim=32)


def test_quants_size_is_checked():
    with pytest.raises(lm.LMHeadError, match="quants"):
        lm.QuantLMHead(np.zeros(2, np.float32), np.zeros(10, np.int8), vocab=2, dim=32)


def test_from_dense_round_trip_error_is_small():
    w, _ = dense_case()
    head = lm.from_dense(w)
    back = dequant_dense(head)
    assert np.max(np.abs(back - w)) <= np.max(np.abs(w)) / 127.0 + 1e-6


# ---- full logits -------------------------------------------------------------

def test_logits_match_dequantised_dense_product():
    w, h = dense_case(seed=2)
    head = lm.from_dense(w)
    np.testing.assert_allclose(head.logits(h), dequant_dense(head) @ h, rtol=1e-5, atol=1e-6)


def test_logits_close_to_unquantised_product():
    w, h = dense_case(seed=4)
    head = lm.from_dense(w)
    exact = w @ h
    assert np.max(np.abs(head.logits(h) - exact)) < 0.05 * np.max(np.abs(exact)) + 1e-3


def test_hidden_size_checked():
    w, _ = dense_case()
    head = lm.from_dense(w)
    with pytest.raises(lm.LMHeadError, match="expected 64"):
        head.logits(np.ones(10))


def test_hidden_nan_rejected():
    w, h = dense_case()
    head = lm.from_dense(w)
    h = h.copy()
    h[0] = np.nan
    with pytest.raises(lm.LMHeadError, match="NaN"):
        head.logits(h)


def test_zero_hidden_gives_zero_logits():
    w, _ = dense_case()
    head = lm.from_dense(w)
    assert np.all(head.logits(np.zeros(64)) == 0.0)


# ---- top-k -------------------------------------------------------------------

def test_top_k_is_sorted_best_first_and_matches_argsort():
    w, h = dense_case(seed=7)
    head = lm.from_dense(w)
    res = head.top_k(h, 5)
    full = head.logits(h)
    expected = np.argsort(-full, kind="stable")[:5]
    assert list(res.ids) == list(expected)
    assert np.all(np.diff(res.logits) <= 0)


def test_top_k_probs_sum_to_softmax_mass_under_one():
    w, h = dense_case(seed=8)
    head = lm.from_dense(w)
    res = head.top_k(h, 3)
    assert np.all(res.probs > 0)
    assert res.probs.sum() <= 1.0 + 1e-9


def test_top_k_probs_match_full_softmax():
    w, h = dense_case(seed=9)
    head = lm.from_dense(w)
    full = head.logits(h).astype(np.float64)
    soft = np.exp(full - full.max())
    soft /= soft.sum()
    res = head.top_k(h, 4)
    np.testing.assert_allclose(res.probs, soft[res.ids], rtol=1e-6)


def test_top_k_one_is_argmax():
    w, h = dense_case(seed=10)
    head = lm.from_dense(w)
    assert head.top_k(h, 1).ids[0] == int(np.argmax(head.logits(h)))


def test_top_k_ties_break_to_lower_id():
    w = np.zeros((4, 32), dtype=np.float32)
    w[1] = 1.0
    w[3] = 1.0
    head = lm.from_dense(w)
    res = head.top_k(np.ones(32), 2)
    assert list(res.ids) == [1, 3]


def test_top_k_all_vocab_returns_every_id():
    w, h = dense_case(vocab=7, seed=11)
    head = lm.from_dense(w)
    res = head.top_k(h, 7)
    assert sorted(res.ids) == list(range(7))


@pytest.mark.parametrize("k", [0, 51])
def test_top_k_out_of_range_rejected(k):
    w, h = dense_case(vocab=50)
    with pytest.raises(lm.LMHeadError):
        lm.from_dense(w).top_k(h, k)


# ---- candidate pre-filter ----------------------------------------------------

def test_candidates_restrict_result_to_allowed_ids():
    w, h = dense_case(seed=12)
    head = lm.from_dense(w)
    allowed = [2, 9, 17, 30, 41]
    res = head.top_k_candidates(h, 3, allowed)
    assert set(res.ids).issubset(set(allowed))


def test_candidate_values_equal_full_logits_for_same_ids():
    w, h = dense_case(seed=13)
    head = lm.from_dense(w)
    full = head.logits(h)
    res = head.top_k_candidates(h, 3, [4, 8, 15, 16])
    for tid, val in zip(res.ids, res.logits):
        assert val == pytest.approx(full[tid], rel=1e-5, abs=1e-6)


def test_candidate_path_matches_full_top_k_when_all_allowed():
    w, h = dense_case(vocab=30, seed=14)
    head = lm.from_dense(w)
    full = head.top_k(h, 5)
    cand = head.top_k_candidates(h, 5, range(30))
    assert list(cand.ids) == list(full.ids)


def test_candidates_deduplicated():
    w, h = dense_case(seed=15)
    head = lm.from_dense(w)
    res = head.top_k_candidates(h, 2, [5, 5, 6, 6, 7])
    assert len(set(res.ids)) == len(res.ids)


def test_candidate_probs_are_softmax_over_candidates():
    w, h = dense_case(seed=16)
    head = lm.from_dense(w)
    cands = [1, 2, 3, 4]
    res = head.top_k_candidates(h, 4, cands)
    assert res.probs.sum() == pytest.approx(1.0, rel=1e-9)


def test_candidate_empty_rejected():
    w, h = dense_case()
    with pytest.raises(lm.LMHeadError, match="empty"):
        lm.from_dense(w).top_k_candidates(h, 1, [])


def test_candidate_outside_vocab_rejected():
    w, h = dense_case(vocab=50)
    with pytest.raises(lm.LMHeadError, match="outside vocabulary"):
        lm.from_dense(w).top_k_candidates(h, 1, [50])


def test_candidate_negative_rejected():
    w, h = dense_case()
    with pytest.raises(lm.LMHeadError):
        lm.from_dense(w).top_k_candidates(h, 1, [-1])


def test_k_larger_than_candidate_set_rejected():
    w, h = dense_case()
    with pytest.raises(lm.LMHeadError, match="candidates"):
        lm.from_dense(w).top_k_candidates(h, 3, [1, 2])


def test_candidate_path_only_dequantises_needed_rows(monkeypatch):
    w, h = dense_case(vocab=50, seed=17)
    head = lm.from_dense(w)
    seen = []
    original = head._rows_dense

    def spy(row_ids):
        seen.append(len(row_ids))
        return original(row_ids)

    monkeypatch.setattr(head, "_rows_dense", spy)
    head.top_k_candidates(h, 2, [3, 4, 5])
    assert seen == [3]


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-026-R2 PASS")
    raise SystemExit(code)
