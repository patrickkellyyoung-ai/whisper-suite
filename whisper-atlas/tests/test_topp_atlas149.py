"""ATLAS-149 acceptance tests: Top-P (nucleus) & Min-P sampler."""

import math
import random

import pytest

from atlas.sampling.topp import (
    greedy_index,
    ranked_indices,
    sample_top_p,
    softmax,
    top_p_probabilities,
)

LOGITS = [0.0, 1.0, 2.0, 3.0]


def test_softmax_sums_to_one_and_preserves_order():
    probs = softmax(LOGITS)
    assert abs(math.fsum(probs) - 1.0) < 1e-12
    assert probs == sorted(probs)
    assert probs[-1] > probs[0]


def test_softmax_is_numerically_stable_for_huge_logits():
    probs = softmax([1000.0, 1001.0, 999.0])
    assert abs(math.fsum(probs) - 1.0) < 1e-12
    assert probs[1] == max(probs)


def test_greedy_and_ranking_break_ties_by_lowest_index():
    assert greedy_index([1.0, 3.0, 3.0, 0.0]) == 1
    assert ranked_indices([2.0, 2.0, 1.0]) == [0, 1, 2]
    assert ranked_indices(LOGITS) == [3, 2, 1, 0]


def test_boundary_p_one_keeps_all_mass():
    # Acceptance boundary: p=1.0 disables Top-P filtering entirely.
    full = softmax(LOGITS)
    assert top_p_probabilities(LOGITS, p=1.0) == full
    assert abs(math.fsum(top_p_probabilities(LOGITS, p=1.0)) - 1.0) < 1e-12


def test_boundary_p_tiny_collapses_to_argmax():
    # Acceptance boundary: p=0.01 keeps only the argmax (nucleus of one).
    assert top_p_probabilities(LOGITS, p=0.01) == [0.0, 0.0, 0.0, 1.0]
    assert top_p_probabilities([5.0, 5.0, 1.0], p=0.01) == [1.0, 0.0, 0.0]


def test_top_p_zeroes_outside_nucleus_and_renormalizes():
    # p=0.7 keeps the top two tokens (cumulative 0.642 then 0.878) and renormalizes.
    probs = top_p_probabilities(LOGITS, p=0.7)
    assert probs[0] == 0.0 and probs[1] == 0.0
    assert abs(math.fsum(probs) - 1.0) < 1e-12
    assert probs[3] > probs[2] > 0.0


def test_top_p_nucleus_grows_with_p():
    small = top_p_probabilities(LOGITS, p=0.3)
    large = top_p_probabilities(LOGITS, p=0.9)
    small_kept = sum(1 for v in small if v > 0.0)
    large_kept = sum(1 for v in large if v > 0.0)
    assert small_kept <= large_kept
    assert small_kept >= 1 and large_kept >= small_kept


def test_min_p_drops_tail_relative_to_max():
    # Min-P keeps tokens >= min_p * max_prob; the tail falls below the floor.
    # max_prob=0.642, floor=0.128 keeps idx2/idx3, drops idx0/idx1.
    probs = top_p_probabilities(LOGITS, p=1.0, min_p=0.2)
    assert probs[0] == 0.0 and probs[1] == 0.0
    assert abs(math.fsum(probs) - 1.0) < 1e-12
    assert probs[3] > probs[2] > 0.0


def test_min_p_high_floor_collapses_to_argmax():
    probs = top_p_probabilities(LOGITS, p=1.0, min_p=0.99)
    assert probs == [0.0, 0.0, 0.0, 1.0]


def test_temperature_sharpens_and_flattens():
    sharp = top_p_probabilities(LOGITS, temperature=0.1)
    plain = top_p_probabilities(LOGITS, temperature=1.0)
    flat = top_p_probabilities(LOGITS, temperature=10.0)
    assert max(sharp) > max(plain) > max(flat)
    assert sharp[-1] > plain[-1] > flat[-1]
    assert flat[0] > plain[0], "flattening lifts the smallest probability"


def test_temperature_zero_is_greedy():
    assert top_p_probabilities(LOGITS, temperature=0.0) == [0.0, 0.0, 0.0, 1.0]
    assert sample_top_p(LOGITS, temperature=0.0, rng=random.Random(1)) == 3
    assert sample_top_p(LOGITS, p=0.5, temperature=0.0) == 3


def test_seeded_sampling_is_reproducible_and_stays_in_nucleus():
    rng_a = random.Random(42)
    rng_b = random.Random(42)
    seq_a = [sample_top_p(LOGITS, p=0.9, rng=rng_a) for _ in range(50)]
    seq_b = [sample_top_p(LOGITS, p=0.9, rng=rng_b) for _ in range(50)]
    assert seq_a == seq_b
    assert set(seq_a) <= {1, 2, 3}
    assert 0 not in seq_a


def test_sampling_distribution_skews_to_high_logits():
    rng = random.Random(7)
    draws = [sample_top_p(LOGITS, rng=rng) for _ in range(4000)]
    counts = [draws.count(i) for i in range(4)]
    assert counts == sorted(counts), f"counts should rise with logits: {counts}"
    assert counts[3] > counts[0] * 5


def test_single_logit_is_always_sampled():
    assert sample_top_p([42.0], rng=random.Random(3)) == 0
    assert top_p_probabilities([42.0], p=0.01) == [1.0]
    assert greedy_index([42.0]) == 0


def test_validation_rejects_bad_inputs():
    with pytest.raises(ValueError) as exc:
        softmax([])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        softmax([1.0, float("nan")])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        softmax([1.0, float("inf")])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        softmax(LOGITS, temperature=-0.5)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        softmax(LOGITS, temperature=0.0)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        top_p_probabilities(LOGITS, p=0.0)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        top_p_probabilities(LOGITS, p=-0.1)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        top_p_probabilities(LOGITS, p=1.5)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        top_p_probabilities(LOGITS, p=1.0, min_p=0.0)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        sample_top_p([], rng=random.Random(1))
    assert isinstance(exc.value, ValueError)
