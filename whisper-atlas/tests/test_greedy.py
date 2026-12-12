"""Tests for the deterministic greedy (argmax) sampler.

Acceptance (ATLAS-147): greedy argmax selection matches expected token IDs on
fixed logits, is deterministic, never mutates caller logits, and supports an
optional ignored index.
"""

import pytest

from atlas.sampling.greedy import GreedySampler, greedy_argmax


def test_argmax_returns_highest_logit_index():
    logits = [0.1, 0.9, 0.3, 0.5]
    assert GreedySampler().sample(logits) == 1


def test_argmax_matches_expected_token_ids_on_fixed_logits():
    """Acceptance: matches expected token IDs on fixed logits."""
    logits = [-2.0, -1.0, 0.0, 1.0, 3.0, 2.0]
    assert GreedySampler().sample(logits) == 4


def test_negative_logits_still_argmax():
    logits = [-5.0, -3.0, -1.0, -2.0]
    assert GreedySampler().sample(logits) == 2


def test_ties_break_toward_lowest_index():
    logits = [0.5, 0.5, 0.5]
    assert GreedySampler().sample(logits) == 0


def test_accepts_sequence_of_floats():
    logits = [0.2, 0.8, 0.4]
    assert GreedySampler().sample(logits) == 1


def test_does_not_mutate_caller_logits():
    logits = [0.1, 0.9, 0.3]
    original = list(logits)
    GreedySampler().sample(logits)
    assert logits == original


def test_module_level_convenience():
    assert greedy_argmax([0.0, 0.0, 1.0, 0.0]) == 2


def test_sample_batch_returns_per_row_argmax():
    batch = [[0.1, 0.9], [0.8, 0.2], [0.5, 0.5]]
    assert GreedySampler().sample_batch(batch) == [1, 0, 0]


def test_call_alias():
    assert GreedySampler()([0.0, 1.0, 0.0]) == 1


def test_empty_logits_raises():
    with pytest.raises(ValueError) as exc:
        GreedySampler().sample([])


    assert isinstance(exc.value, ValueError)
def test_2d_logits_to_sample_raises():
    with pytest.raises(ValueError) as exc:
        GreedySampler().sample([[0.1, 0.9], [0.2, 0.8]])


    assert isinstance(exc.value, ValueError)
def test_ignore_index_skips_forbidden_token():
    # argmax is index 1, but it is ignored -> falls back to index 2
    logits = [0.1, 0.9, 0.8, 0.2]
    assert GreedySampler(ignore_index=1).sample(logits) == 2


def test_ignore_index_out_of_range_raises():
    with pytest.raises(ValueError) as exc:
        GreedySampler(ignore_index=99).sample([0.1, 0.9])


    assert isinstance(exc.value, ValueError)
def test_deterministic_across_repeated_calls():
    logits = [0.3, 0.1, 0.7, 0.2, 0.6]
    sampler = GreedySampler()
    results = {sampler.sample(logits) for _ in range(100)}
    assert results == {2}


def test_deterministic_across_instances():
    logits = [0.3, 0.1, 0.7, 0.2, 0.6]
    a = GreedySampler().sample(logits)
    b = GreedySampler().sample(logits)
    assert a == b
