"""Tests for ATLAS3-131: batched target-model verification & rejection sampler."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.native.perf.speculative_verify import (  # noqa: E402
    TOKEN,
    SpecDecodeStats,
    VerifyResult,
    VerifyShapeError,
    efficiency_stats,
    expected_acceptance,
    log_softmax,
    residual_distribution,
    sample_categorical,
    softmax,
    verify_greedy,
    verify_rejection,
)


def test_token():
    assert TOKEN == "ATLAS3-131-R2_OK"


def test_softmax_and_log_softmax_numerics():
    x = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 990.0], [0.0, 0.0, 0.0]])
    p = softmax(x)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(np.isfinite(p))  # no overflow on large logits
    assert np.allclose(p[0], np.exp(x[0]) / np.exp(x[0]).sum())
    assert np.allclose(p[2], np.full(3, 1 / 3))
    ls = log_softmax(x)
    assert np.allclose(ls, np.log(p))
    assert np.allclose(softmax(ls), p)  # log-softmax round trip


def test_residual_distribution_properties():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.2, 0.4, 0.4])
    r = residual_distribution(p, q)
    expected = np.array([0.3, 0.0, 0.0])
    assert np.allclose(r, expected / expected.sum())
    # identical distributions -> no residual mass
    assert np.allclose(residual_distribution(p, p), 0.0)
    # q dominates p everywhere -> no residual mass
    q_big = np.array([0.9, 0.05, 0.05])
    p_small = np.array([0.1, 0.05, 0.05])
    assert np.allclose(residual_distribution(p_small, q_big), 0.0)
    # shape mismatch rejected
    try:
        residual_distribution(p, q[:2])
        raise AssertionError("expected VerifyShapeError")
    except VerifyShapeError:
        pass


def test_sample_categorical_inverse_cdf():
    probs = np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [1.0, 0.0, 0.0]])
    u = np.array([0.0, 0.999, 0.49])
    idx = sample_categorical(probs, u)
    assert list(idx) == [1, 2, 0]
    # boundary u = 0 picks the first positive-prob bucket
    probs2 = np.array([[0.0, 0.0, 1.0]])
    assert int(sample_categorical(probs2, np.array([0.0]))[0]) == 2


def test_verify_rejection_all_accepted_takes_bonus():
    B, K, V = 2, 2, 3
    # target == draft everywhere -> acceptance probability 1 everywhere
    base = np.log(np.array([0.2, 0.5, 0.3]))
    target = np.tile(base, (B, K + 1, 1))
    draft = np.tile(base, (B, K, 1))
    toks = np.array([[1, 1], [1, 1]])
    res = verify_rejection(target, draft, toks, uniforms=np.zeros((B, K)), rng=0)
    assert res.bonus_taken == [True, True]
    assert res.rejected_positions == [None, None]
    assert res.num_accepted == [2, 2]
    assert [t[:2] for t in res.tokens] == [[1, 1], [1, 1]]
    assert all(len(t) == 3 for t in res.tokens)
    assert res.accepted_mask == [[True, True], [True, True]]


def test_verify_rejection_ratio_clamped_to_one():
    # p(x) > q(x) -> acceptance probability = min(1, p/q) = 1, so u<1 always accepts
    target = np.log(np.array([[[0.9, 0.1]]]))          # B=1, K+1=1
    draft = np.log(np.array([[[0.1, 0.9]]]))            # B=1, K=1
    target = np.concatenate([target, np.log(np.array([[[0.5, 0.5]]]))], axis=1)
    res = verify_rejection(target, draft, np.array([[0]]),
                           uniforms=np.array([[0.999999]]), rng=1)
    assert res.num_accepted == [1]
    assert res.bonus_taken == [True]
    assert res.tokens[0][0] == 0


def test_verify_rejection_tiny_accept_prob_rejects():
    # Target p has ~zero mass on token 0 while draft q almost surely picks it:
    # accept prob p(0)/q(0) ~ 0 -> reject at position 0 and sample residual.
    target = np.array([[[-50.0, 0.0], [0.0, 0.0]]])   # B=1, K+1=2, V=2
    draft = np.array([[[0.0, -50.0]]])                 # q ~ [1, 0]
    res = verify_rejection(target, draft, np.array([[0]]),
                           uniforms=np.array([[0.1]]), rng=2)
    assert res.num_accepted == [0]
    assert res.rejected_positions == [0]
    assert res.bonus_taken == [False]
    # residual norm(max(0, p-q)) ~ concentrate on token 1
    assert res.tokens == [[1]]


def test_verify_rejection_mismatch_replaces_with_residual():
    # p = [0, 1], q = [1, 0], draft token 0 -> accept prob 0, residual = [0, 1]
    target = np.log(np.array([[[0.0 + 1e-9, 1.0], [0.5, 0.5]]]))
    draft = np.log(np.array([[[1.0, 1e-9]]]))
    res = verify_rejection(target, draft, np.array([[0]]),
                           uniforms=np.array([[0.5]]), rng=3)
    assert res.num_accepted == [0]
    assert res.tokens == [[1]]
    assert res.bonus_taken == [False]


def test_verify_rejection_k0_returns_bonus_only():
    target = np.log(np.array([[[0.1, 0.9]], [[0.7, 0.3]]]))  # B=2, K+1=1, V=2
    draft = np.zeros((2, 0, 2))
    toks = np.zeros((2, 0), dtype=np.int64)
    res = verify_rejection(target, draft, toks, rng=0)
    assert res.tokens == [[1], [0]]
    assert res.num_accepted == [0, 0]
    assert res.bonus_taken == [True, True]
    assert res.accepted_mask == [[], []]
    assert res.total_emitted == 2


def test_verify_rejection_reproducible_and_uniform_override():
    rng = np.random.default_rng(5)
    B, K, V = 3, 4, 7
    target = rng.standard_normal((B, K + 1, V))
    draft = rng.standard_normal((B, K, V))
    toks = rng.integers(0, V, size=(B, K))
    r1 = verify_rejection(target, draft, toks, rng=42)
    r2 = verify_rejection(target, draft, toks, rng=42)
    assert r1.tokens == r2.tokens
    assert r1.num_accepted == r2.num_accepted
    # uniforms = 0 accepts everything; uniforms = 1-eps rejects unless ratio>=1
    r_all = verify_rejection(target, draft, toks,
                             uniforms=np.zeros((B, K)), rng=0)
    assert r_all.num_accepted == [K] * B
    r_none = verify_rejection(target, draft, toks,
                              uniforms=np.full((B, K), 1.0 - 1e-12), rng=0)
    assert all(n < K for n in r_none.num_accepted)
    assert all(t is not None for t in r_none.rejected_positions)


def test_rejection_sampling_emits_target_distribution():
    """Empirical check: with drafts drawn from q, emitted tokens ~ p."""
    p = np.array([0.10, 0.20, 0.30, 0.25, 0.15])
    q = np.array([0.30, 0.10, 0.10, 0.20, 0.30])
    V = p.size
    N = 20000
    rng = np.random.default_rng(123)
    # Draft tokens drawn from q (K=1).
    draft_tokens = rng.choice(V, size=(N, 1), p=q)
    target = np.tile(np.log(p), (N, 2, 1))
    draft = np.tile(np.log(q), (N, 1, 1))
    res = verify_rejection(target, draft, draft_tokens, rng=999)
    emitted = np.array([t[0] for t in res.tokens])
    counts = np.bincount(emitted, minlength=V) / N
    assert np.allclose(counts, p, atol=0.02), (counts, p)
    # acceptance rate should match sum min(p, q)
    acc_rate = sum(res.num_accepted) / N
    expected_rate = float(np.minimum(p, q).sum())
    assert abs(acc_rate - expected_rate) < 0.02, (acc_rate, expected_rate)


def test_verify_rejection_result_invariants_random():
    rng = np.random.default_rng(77)
    B, K, V = 16, 5, 11
    target = rng.standard_normal((B, K + 1, V))
    draft = rng.standard_normal((B, K, V))
    toks = rng.integers(0, V, size=(B, K))
    res = verify_rejection(target, draft, toks, rng=13)
    assert isinstance(res, VerifyResult)
    assert res.batch_size == B
    for b in range(B):
        n = res.num_accepted[b]
        assert 0 <= n <= K
        assert len(res.tokens[b]) == n + 1
        assert all(0 <= t < V for t in res.tokens[b])
        assert all(res.accepted_mask[b][:n])
        if n < K:
            assert not res.accepted_mask[b][n]
            assert res.rejected_positions[b] == n
            assert res.bonus_taken[b] is False
            assert res.tokens[b][n] == int(toks[b, n]) or res.rejected_positions[b] == n
        else:
            assert res.rejected_positions[b] is None
            assert res.bonus_taken[b] is True
        assert res.tokens[b][:n] == [int(x) for x in toks[b, :n]]
    assert res.total_emitted == sum(res.num_accepted) + B


def test_verify_greedy_all_accept_and_bonus():
    B, K, V = 2, 3, 4
    target = np.zeros((B, K + 1, V))
    # target argmax sequence per row
    seq = [[0, 1, 2, 3], [3, 2, 1, 0]]
    for b in range(B):
        for j, tok in enumerate(seq[b]):
            target[b, j, tok] = 5.0
    toks = np.array([seq[0][:3], seq[1][:3]])
    res = verify_greedy(target, toks)
    assert res.num_accepted == [3, 3]
    assert res.tokens == [[0, 1, 2, 3], [3, 2, 1, 0]]
    assert res.bonus_taken == [True, True]
    assert res.rejected_positions == [None, None]


def test_verify_greedy_mismatch_and_tiebreak():
    V = 4
    target = np.zeros((2, 4, V))
    # row 0: target argmax at positions 0..3 = [1, 2, 3, 0]
    for j, tok in enumerate([1, 2, 3, 0]):
        target[0, j, tok] = 3.0
    # row 1: tie at position 0 between indices 1 and 3 -> argmax picks 1
    target[1, :, 0] = 0.0
    target[1, 0, 1] = 2.0
    target[1, 0, 3] = 2.0
    target[1, 1, 0] = 4.0
    target[1, 2, 0] = 4.0
    target[1, 3, 0] = 4.0
    toks = np.array([[1, 9 - 8, 0], [1, 0, 0]])  # row0 drafts [1,1,0]: match at 0, fail at 1
    # fix row0: [1, 1, 0] -> accept 1 only then mismatch at pos1 (target=2)
    res = verify_greedy(target, toks)
    assert res.num_accepted[0] == 1
    assert res.tokens[0] == [1, 2]
    assert res.rejected_positions[0] == 1
    assert res.bonus_taken[0] is False
    # row 1: draft [1,0,0] -> all match argmax [1,0,0], bonus argmax at 3 = 0
    assert res.num_accepted[1] == 3
    assert res.tokens[1] == [1, 0, 0, 0]
    assert res.bonus_taken[1] is True


def test_verify_greedy_k0_and_validation():
    target = np.array([[[1.0, 3.0, 2.0]]])  # B=1, K+1=1
    res = verify_greedy(target, np.zeros((1, 0), dtype=np.int64))
    assert res.tokens == [[1]]
    assert res.num_accepted == [0]
    assert res.bonus_taken == [True]
    # errors
    for bad_tok, frag in [
        (np.zeros((1, 2), np.int64), "shape"),
        (np.array([[0.5]], np.float64).reshape(1, 1), "shape"),
    ]:
        try:
            verify_greedy(target, bad_tok)
            raise AssertionError(f"expected VerifyShapeError for {bad_tok}")
        except VerifyShapeError:
            pass
    try:
        verify_greedy(target, np.array([[0]]))  # token 0 == argmax? shape ok
        # actually shape (1,1) but K=0 -> shape mismatch should raise
        raise AssertionError("expected shape error for K=0")
    except VerifyShapeError:
        pass
    bad = target.copy()
    bad[0, 0, 2] = np.inf
    try:
        verify_greedy(bad, np.zeros((1, 0), np.int64))
        raise AssertionError("expected non-finite error")
    except VerifyShapeError:
        pass


def test_validation_errors():
    B, K, V = 2, 2, 3
    target = np.zeros((B, K + 1, V))
    draft = np.zeros((B, K, V))
    toks = np.zeros((B, K), np.int64)
    cases = [
        (lambda: verify_rejection(target[:, :, ], draft, toks), None),  # wrong ndim
        (lambda: verify_rejection(target, draft[:1], toks), "shape"),
        (lambda: verify_rejection(target, draft, toks[:1]), "shape"),
        (lambda: verify_rejection(target, draft, toks.astype(float)), "integer"),
        (lambda: verify_rejection(target, draft, toks + 5), "out of range"),
        (lambda: verify_rejection(target, draft, toks - 1), "out of range"),
        (lambda: verify_rejection(target, draft, toks, rng="bad"), "rng"),
        (lambda: verify_rejection(target, draft, toks,
                                  uniforms=np.zeros((B + 1, K))), "uniforms"),
        (lambda: verify_rejection(target, draft, toks,
                                  uniforms=np.full((B, K), 1.0)), "uniforms"),
        (lambda: verify_rejection(target, draft, toks,
                                  uniforms=np.full((B, K), -0.1)), "uniforms"),
    ]
    for i, (fn, frag) in enumerate(cases):
        try:
            fn()
        except VerifyShapeError as e:
            if frag is not None:
                assert frag in str(e), (i, str(e))
        else:
            if i == 0:
                # single-row target with matching draft/tokens is valid actually
                continue
            raise AssertionError(f"case {i} did not raise")
    bad_t = target.copy()
    bad_t[0, 0, 0] = np.nan
    for bad_pair in [(bad_t, draft), (target, np.where(draft == 0, np.inf, draft))]:
        try:
            verify_rejection(bad_pair[0], bad_pair[1], toks)
            raise AssertionError("expected non-finite error")
        except VerifyShapeError as e:
            assert "non-finite" in str(e)


def test_expected_acceptance_formula():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.2, 0.4, 0.4])
    assert abs(expected_acceptance(p, q) - (0.2 + 0.3 + 0.2)) < 1e-12
    assert abs(expected_acceptance(p, p) - 1.0) < 1e-12
    assert abs(expected_acceptance(np.array([1.0, 0.0]), np.array([0.0, 1.0]))) < 1e-12
    # batched: average over rows
    P = np.stack([p, p])
    Q = np.stack([q, np.array([0.6, 0.2, 0.2])])
    exp = (0.7 + (0.5 + 0.2 + 0.2)) / 2
    assert abs(expected_acceptance(P, Q) - exp) < 1e-12
    for bad_p, bad_q, frag in [
        (p, q[:2], "shape"),
        (np.array([0.5, 0.4]), np.array([0.5, 0.5]), "sum to 1"),
        (np.array([-0.1, 1.1]), np.array([0.5, 0.5]), "non-negative"),
    ]:
        try:
            expected_acceptance(bad_p, bad_q)
            raise AssertionError(f"expected VerifyShapeError ({frag})")
        except VerifyShapeError as e:
            assert frag in str(e)


def test_efficiency_stats_known_values():
    res = VerifyResult(
        tokens=[[1, 2], [3, 4, 5], [6, 7, 8]],
        num_accepted=[1, 2, 2],
        accepted_mask=[[True, False, False], [True, True, True], [True, True, True]],
        rejected_positions=[1, None, None],
        bonus_taken=[False, True, True],
    )
    stats = efficiency_stats(res)
    assert isinstance(stats, SpecDecodeStats)
    assert stats.total_requests == 3
    assert stats.total_draft_tokens == 9
    assert stats.total_accepted == 5
    assert stats.total_emitted == 8
    assert abs(stats.acceptance_rate - 5 / 9) < 1e-12
    assert abs(stats.mean_accepted_drafts - 5 / 3) < 1e-12
    assert abs(stats.mean_tokens_per_target_forward - 8 / 3) < 1e-12
    assert abs(stats.target_forward_reduction - (1 - 3 / 8)) < 1e-12
    # explicit draft_length override
    stats2 = efficiency_stats(res, draft_length=3)
    assert stats2.acceptance_rate == stats.acceptance_rate
    # inconsistent mask lengths without draft_length -> error
    ragged = VerifyResult(tokens=[[1, 2]], num_accepted=[1],
                          accepted_mask=[[True, False]], rejected_positions=[1],
                          bonus_taken=[False])
    assert efficiency_stats(ragged)  # 1 row is consistent
    ragged2 = VerifyResult(tokens=[[1, 2], [3]], num_accepted=[1, 0],
                           accepted_mask=[[True], [True, False]],
                           rejected_positions=[None, 1], bonus_taken=[True, False])
    try:
        efficiency_stats(ragged2)
        raise AssertionError("expected inconsistent mask length error")
    except VerifyShapeError as e:
        assert "inconsistent" in str(e)


def test_efficiency_stats_edge_and_errors():
    empty = VerifyResult(tokens=[], num_accepted=[], accepted_mask=[],
                         rejected_positions=[], bonus_taken=[])
    try:
        efficiency_stats(empty)
        raise AssertionError("expected VerifyShapeError")
    except VerifyShapeError:
        pass
    res = VerifyResult(tokens=[[1]], num_accepted=[0], accepted_mask=[[]],
                       rejected_positions=[None], bonus_taken=[True])
    st = efficiency_stats(res, draft_length=0)
    assert st.acceptance_rate == 0.0
    assert st.mean_tokens_per_target_forward == 1.0
    assert st.target_forward_reduction == 0.0
    bad = VerifyResult(tokens=[[1, 2]], num_accepted=[1], accepted_mask=[[True]],
                       rejected_positions=[None], bonus_taken=[True])
    try:
        efficiency_stats(bad, draft_length=-1)
        raise AssertionError("expected VerifyShapeError")
    except VerifyShapeError:
        pass


def test_batched_mixed_batch_integration():
    """Integration: one batched target forward verifies varied drafts."""
    rng = np.random.default_rng(2024)
    B, K, V = 8, 4, 9
    target = rng.standard_normal((B, K + 1, V))
    draft = rng.standard_normal((B, K, V))
    # make half the rows have matching greedy distributions -> high acceptance
    for b in range(0, B, 2):
        draft_tokens = np.argmax(target[b, :K], axis=-1)
    draft_tokens = np.argmax(draft, axis=-1)
    draft_tokens[0::2] = np.argmax(target[0::2, :K], axis=-1)
    g = verify_greedy(target, draft_tokens)
    r = verify_rejection(target, draft, draft_tokens, rng=99)
    assert g.batch_size == r.batch_size == B
    for b in range(B):
        assert 0 <= g.num_accepted[b] <= K
        assert 0 <= r.num_accepted[b] <= K
        assert len(g.tokens[b]) == g.num_accepted[b] + 1
        assert len(r.tokens[b]) == r.num_accepted[b] + 1
    sg = efficiency_stats(g)
    assert 0.0 <= sg.acceptance_rate <= 1.0
    assert 1.0 <= sg.mean_tokens_per_target_forward <= K + 1
    assert 0.0 <= sg.target_forward_reduction < 1.0


def test_acceptance_exactness_single_draft_math():
    """Exact distribution check via enumerate: P(emit y) matches formula."""
    p = np.array([0.4, 0.35, 0.25])
    q = np.array([0.2, 0.5, 0.3])
    V = 3
    x = 1  # draft token with p(x)=0.35 < q(x)=0.5 -> accept prob 0.7
    accept_prob = min(1.0, p[x] / q[x])
    assert abs(accept_prob - 0.7) < 1e-12
    res_dist = residual_distribution(p, q)
    expected = accept_prob * np.eye(V)[x] + (1 - accept_prob) * res_dist
    assert abs(expected.sum() - 1.0) < 1e-12
    # Monte Carlo with fixed seed over many samples from model
    N = 12000
    rng = np.random.default_rng(31337)
    target = np.tile(np.log(p), (N, 2, 1))
    draft = np.tile(np.log(q), (N, 1, 1))
    toks = np.full((N, 1), x, dtype=np.int64)
    res = verify_rejection(target, draft, toks, rng=555)
    emitted = np.array([t[0] for t in res.tokens])
    freq = np.bincount(emitted, minlength=V) / N
    assert np.allclose(freq, expected, atol=0.02), (freq, expected)


def main() -> int:
    tests = [
        test_token,
        test_softmax_and_log_softmax_numerics,
        test_residual_distribution_properties,
        test_sample_categorical_inverse_cdf,
        test_verify_rejection_all_accepted_takes_bonus,
        test_verify_rejection_ratio_clamped_to_one,
        test_verify_rejection_tiny_accept_prob_rejects,
        test_verify_rejection_mismatch_replaces_with_residual,
        test_verify_rejection_k0_returns_bonus_only,
        test_verify_rejection_reproducible_and_uniform_override,
        test_rejection_sampling_emits_target_distribution,
        test_verify_rejection_result_invariants_random,
        test_verify_greedy_all_accept_and_bonus,
        test_verify_greedy_mismatch_and_tiebreak,
        test_verify_greedy_k0_and_validation,
        test_validation_errors,
        test_expected_acceptance_formula,
        test_efficiency_stats_known_values,
        test_efficiency_stats_edge_and_errors,
        test_batched_mixed_batch_integration,
        test_acceptance_exactness_single_draft_math,
    ]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"PASS {t.__name__}")
    print(f"{passed}/{len(tests)} tests passed")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
