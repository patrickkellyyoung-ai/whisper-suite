"""ATLAS-148 acceptance tests: temperature & Top-K sampler."""

import math
import random

import pytest

from atlas.sampling.topk import (
    greedy_index,
    ranked_indices,
    sample_top_k,
    softmax,
    top_k_probabilities,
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


def test_top_k_one_puts_all_mass_on_argmax():
    assert top_k_probabilities(LOGITS, k=1) == [0.0, 0.0, 0.0, 1.0]
    assert top_k_probabilities([5.0, 5.0, 1.0], k=1) == [1.0, 0.0, 0.0]


def test_top_k_zeroes_outside_and_renormalizes():
    probs = top_k_probabilities(LOGITS, k=2)
    assert probs[0] == 0.0 and probs[1] == 0.0
    assert abs(math.fsum(probs) - 1.0) < 1e-12
    assert probs[3] > probs[2] > 0.0


def test_top_k_none_and_oversized_k_disable_filtering():
    full = softmax(LOGITS)
    assert top_k_probabilities(LOGITS, k=None) == full
    assert top_k_probabilities(LOGITS, k=99) == full
    assert top_k_probabilities(LOGITS, k=4) == full


def test_temperature_sharpens_and_flattens():
    sharp = top_k_probabilities(LOGITS, temperature=0.1)
    plain = top_k_probabilities(LOGITS, temperature=1.0)
    flat = top_k_probabilities(LOGITS, temperature=10.0)
    assert max(sharp) > max(plain) > max(flat)
    assert sharp[-1] > plain[-1] > flat[-1]
    assert flat[0] > plain[0], "flattening lifts the smallest probability"


def test_temperature_zero_is_greedy():
    assert top_k_probabilities(LOGITS, temperature=0.0) == [0.0, 0.0, 0.0, 1.0]
    assert sample_top_k(LOGITS, temperature=0.0, rng=random.Random(1)) == 3
    assert sample_top_k(LOGITS, k=2, temperature=0.0) == 3


def test_seeded_sampling_is_reproducible_and_stays_in_top_k():
    rng_a = random.Random(42)
    rng_b = random.Random(42)
    seq_a = [sample_top_k(LOGITS, k=3, rng=rng_a) for _ in range(50)]
    seq_b = [sample_top_k(LOGITS, k=3, rng=rng_b) for _ in range(50)]
    assert seq_a == seq_b
    assert set(seq_a) <= {1, 2, 3}
    assert 0 not in seq_a


def test_sampling_distribution_skews_to_high_logits():
    rng = random.Random(7)
    draws = [sample_top_k(LOGITS, rng=rng) for _ in range(4000)]
    counts = [draws.count(i) for i in range(4)]
    assert counts == sorted(counts), f"counts should rise with logits: {counts}"
    assert counts[3] > counts[0] * 5


def test_single_logit_is_always_sampled():
    assert sample_top_k([42.0], rng=random.Random(3)) == 0
    assert top_k_probabilities([42.0], k=5) == [1.0]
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
        top_k_probabilities(LOGITS, k=0)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        top_k_probabilities(LOGITS, k=-2)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(TypeError) as exc:
        top_k_probabilities(LOGITS, k=2.5)  # type: ignore[arg-type]
    assert isinstance(exc.value, TypeError)
    with pytest.raises(ValueError) as exc:
        sample_top_k([], rng=random.Random(1))
    assert isinstance(exc.value, ValueError)
