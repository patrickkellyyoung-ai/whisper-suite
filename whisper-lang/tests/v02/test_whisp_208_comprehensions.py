"""Acceptance test for WHISP-208: List/Map comprehensions, slices & spread syntax."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from whisper_lang.vm.comprehensions import (  # noqa: E402
    Spread,
    eval_list_comprehension,
    eval_map_comprehension,
    expand_list_spread,
    expand_map_spread,
    index_seq,
    slice_seq,
)


def test_list_and_map_comprehensions() -> None:
    squares = eval_list_comprehension(range(6), lambda x: x * x, lambda x: x % 2 == 0)
    assert squares == [0, 4, 16]

    mapping = eval_map_comprehension(["a", "bb", "ccc"], lambda s: s, lambda s: len(s), lambda s: len(s) >= 2)
    assert mapping == {"bb": 2, "ccc": 3}


def test_negative_indexing_and_slicing() -> None:
    xs = [10, 20, 30, 40, 50]
    assert index_seq(xs, -1) == 50
    assert index_seq(xs, -5) == 10
    assert slice_seq(xs, 1, 4) == [20, 30, 40]
    assert slice_seq(xs, -3, None) == [30, 40, 50]
    assert slice_seq(xs, None, None, -1) == [50, 40, 30, 20, 10]


def test_list_and_map_spread_literals() -> None:
    base = [2, 3]
    merged_list = expand_list_spread([1, Spread(base), 4])
    assert merged_list == [1, 2, 3, 4]

    defaults = {"host": "localhost", "port": 8080}
    merged_map = expand_map_spread([Spread(defaults), ("port", 9000), ("tls", True)])
    assert merged_map == {"host": "localhost", "port": 9000, "tls": True}


if __name__ == "__main__":
    test_list_and_map_comprehensions()
    test_negative_indexing_and_slicing()
    test_list_and_map_spread_literals()
    print("WHISP-208 PASS: comprehensions, slices, negative indexing & spread verified.")