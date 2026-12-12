"""Tests for the ATLAS-153 context-length guard & truncation policy."""
import pytest

from atlas.engine.context import (
    ContextGuard,
    ContextOverflowError,
    ContextPolicy,
)


def test_in_limit_prompt_is_noop():
    g = ContextGuard(4, ContextPolicy.ERROR)
    assert g.prepare([1, 2, 3]) == [1, 2, 3]
    assert g.truncate([1, 2, 3]) == ([1, 2, 3], 0)


def test_error_policy_raises_on_overflow():
    g = ContextGuard(4, ContextPolicy.ERROR)
    with pytest.raises(ContextOverflowError) as excinfo:
        g.prepare([1, 2, 3, 4, 5])
    assert excinfo.value.prompt_len == 5
    assert excinfo.value.context_length == 4


def test_sliding_truncate_keeps_tail_window():
    g = ContextGuard(4, ContextPolicy.SLIDING_TRUNCATE)
    kept, dropped = g.truncate([1, 2, 3, 4, 5, 6, 7])
    assert kept == [4, 5, 6, 7]
    assert dropped == 3
    assert g.prepare([1, 2, 3, 4, 5, 6, 7]) == [4, 5, 6, 7]


def test_boundary_exactly_context_length_allowed():
    g = ContextGuard(4, ContextPolicy.ERROR)
    assert g.prepare([1, 2, 3, 4]) == [1, 2, 3, 4]
    g2 = ContextGuard(4, ContextPolicy.SLIDING_TRUNCATE)
    assert g2.prepare([1, 2, 3, 4]) == [1, 2, 3, 4]


def test_caller_list_never_mutated():
    g = ContextGuard(4, ContextPolicy.SLIDING_TRUNCATE)
    src = [1, 2, 3, 4, 5, 6]
    g.prepare(src)
    assert src == [1, 2, 3, 4, 5, 6]


def test_policy_accepts_string_form():
    g = ContextGuard(4, "sliding_truncate")
    assert g.policy is ContextPolicy.SLIDING_TRUNCATE


def test_invalid_context_length_rejected():
    with pytest.raises(ValueError) as exc:
        ContextGuard(0)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        ContextGuard(-1)


    assert isinstance(exc.value, ValueError)
def test_invalid_policy_rejected():
    with pytest.raises(ValueError) as exc:
        ContextGuard(4, "bogus")


    assert isinstance(exc.value, ValueError)
def test_call_duck_types_prepare():
    g = ContextGuard(3, ContextPolicy.SLIDING_TRUNCATE)
    assert g([1, 2, 3, 4, 5]) == [3, 4, 5]


def test_empty_prompt_is_in_limit():
    g = ContextGuard(4, ContextPolicy.ERROR)
    assert g.prepare([]) == []
    assert g.truncate([]) == ([], 0)
