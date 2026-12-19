"""Tests for the interval merge/overlap library (WHISP-458)."""

from __future__ import annotations

import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.interval_lib import (  # noqa: E402
    EXPORTS,
    PASS_TOKEN,
    Interval,
    IntervalError,
    contains,
    from_dates,
    gaps,
    intersection,
    merge,
    overlaps,
    point_in,
    subtract,
    total_length,
    touches,
)


# ------------------------------------------------------------------ construction
def test_basic_interval_keeps_endpoints():
    span = Interval(1, 5)
    assert span.start == 1 and span.end == 5
    assert span.closed_left and span.closed_right


def test_reversed_range_rejected():
    with pytest.raises(IntervalError) as info:
        Interval(5, 1)
    assert info.value.code == "BAD_RANGE"


def test_non_boolean_flags_rejected():
    with pytest.raises(IntervalError) as info:
        Interval(1, 2, closed_left="yes")  # type: ignore[arg-type]
    assert info.value.code == "BAD_CLOSED"


def test_incomparable_endpoints_rejected():
    with pytest.raises(IntervalError) as info:
        Interval("a", 2)  # type: ignore[arg-type]
    assert info.value.code == "BAD_TYPE"


def test_empty_interval_detection():
    assert Interval(3, 3, closed_right=False).empty is True
    assert Interval(3, 3).empty is False
    assert Interval(1, 3).empty is False


def test_length_numeric_and_temporal():
    assert Interval(1, 5).length == 4
    start = datetime(2026, 1, 1, 9)
    assert Interval(start, start + timedelta(hours=2)).length == timedelta(hours=2)


def test_length_of_empty_interval_is_zero():
    assert Interval(4, 4, closed_left=False).length == 0


def test_with_closed_returns_new_interval():
    span = Interval(1, 5)
    half_open = span.with_closed(True, False)
    assert half_open.closed_right is False
    assert span.closed_right is True


# ------------------------------------------------------------------ contains
def test_contains_inside():
    assert Interval(1, 5).contains(3) is True


def test_contains_endpoints_when_closed():
    span = Interval(1, 5)
    assert span.contains(1) and span.contains(5)


def test_contains_endpoints_excluded_when_open():
    span = Interval(1, 5, False, False)
    assert span.contains(1) is False
    assert span.contains(5) is False
    assert span.contains(3) is True


def test_contains_outside():
    assert Interval(1, 5).contains(0) is False
    assert Interval(1, 5).contains(6) is False


def test_empty_interval_contains_nothing():
    assert Interval(2, 2, False, True).contains(2) is False


def test_contains_rejects_incomparable_point():
    with pytest.raises(IntervalError) as info:
        Interval(1, 5).contains("x")
    assert info.value.code == "BAD_POINT"


def test_contains_functional_form():
    assert contains(Interval(2, 4), 3) is True


# ------------------------------------------------------------------ overlap
def test_overlapping_intervals():
    assert overlaps(Interval(1, 5), Interval(4, 9)) is True


def test_disjoint_intervals():
    assert overlaps(Interval(1, 5), Interval(6, 9)) is False


def test_touching_inclusive_intervals_overlap():
    assert overlaps(Interval(1, 5), Interval(5, 9)) is True


def test_touching_with_open_end_does_not_overlap():
    assert overlaps(Interval(1, 5, closed_right=False), Interval(5, 9)) is False


def test_nested_interval_overlaps():
    assert overlaps(Interval(1, 10), Interval(4, 6)) is True


def test_identical_intervals_overlap():
    assert overlaps(Interval(3, 7), Interval(3, 7)) is True


def test_point_interval_overlaps_container():
    assert overlaps(Interval(5, 5), Interval(1, 9)) is True


def test_empty_interval_never_overlaps():
    assert overlaps(Interval(5, 5, False, True), Interval(1, 9)) is False


def test_overlaps_requires_interval():
    with pytest.raises(IntervalError):
        overlaps(Interval(1, 2), (1, 2))  # type: ignore[arg-type]


def test_touches_requires_shared_closed_endpoint():
    assert touches(Interval(1, 5), Interval(5, 9)) is True
    assert touches(Interval(1, 5, closed_right=False), Interval(5, 9)) is False
    assert touches(Interval(1, 4), Interval(5, 9)) is False


# ------------------------------------------------------------------ intersection
def test_intersection_of_overlap():
    assert intersection(Interval(1, 5), Interval(4, 9)) == Interval(4, 5)


def test_intersection_of_nested_returns_inner():
    assert intersection(Interval(1, 10), Interval(4, 6)) == Interval(4, 6)


def test_intersection_of_disjoint_is_none():
    assert intersection(Interval(1, 2), Interval(5, 6)) is None


def test_intersection_at_single_point():
    result = intersection(Interval(1, 5), Interval(5, 9))
    assert result == Interval(5, 5)


def test_intersection_respects_open_ends():
    result = intersection(Interval(1, 5, closed_right=False), Interval(5, 9))
    assert result is None


# ------------------------------------------------------------------ merge
def test_merge_sorts_and_coalesces():
    assert merge([Interval(4, 9), Interval(1, 5)]) == [Interval(1, 9)]


def test_merge_keeps_disjoint():
    assert merge([Interval(1, 2), Interval(5, 6)]) == [Interval(1, 2), Interval(5, 6)]


def test_merge_joins_touching():
    assert merge([Interval(1, 3), Interval(3, 5)]) == [Interval(1, 5)]


def test_merge_does_not_join_when_end_open():
    merged = merge([Interval(1, 3, closed_right=False), Interval(3, 5)])
    assert len(merged) == 2


def test_merge_absorbs_nested():
    assert merge([Interval(1, 10), Interval(3, 4)]) == [Interval(1, 10)]


def test_merge_handles_duplicates():
    assert merge([Interval(2, 4), Interval(2, 4)]) == [Interval(2, 4)]


def test_merge_skips_empty_intervals():
    assert merge([Interval(2, 2, False, True), Interval(1, 3)]) == [Interval(1, 3)]


def test_merge_of_empty_list():
    assert merge([]) == []


def test_merge_chain_of_overlaps():
    merged = merge([Interval(1, 3), Interval(2, 5), Interval(4, 8), Interval(9, 10)])
    assert merged == [Interval(1, 8), Interval(9, 10)]


def test_merge_rejects_non_interval():
    with pytest.raises(IntervalError):
        merge([Interval(1, 2), "nope"])  # type: ignore[list-item]


# ------------------------------------------------------------------ coverage
def test_total_length_does_not_double_count():
    assert total_length([Interval(1, 5), Interval(4, 9)]) == 8


def test_total_length_of_disjoint():
    assert total_length([Interval(1, 2), Interval(5, 7)]) == 3


def test_total_length_of_empty_collection():
    assert total_length([]) == 0


def test_total_length_of_datetimes():
    start = datetime(2026, 1, 1, 8)
    windows = [
        Interval(start, start + timedelta(hours=2)),
        Interval(start + timedelta(hours=1), start + timedelta(hours=4)),
    ]
    assert total_length(windows) == timedelta(hours=4)


# ------------------------------------------------------------------ gaps
def test_gaps_between_merged_intervals():
    holes = gaps([Interval(1, 3), Interval(6, 8)])
    assert holes == [Interval(3, 6, closed_left=False, closed_right=False)]


def test_gaps_with_no_holes():
    assert gaps([Interval(1, 3), Interval(3, 5)]) == []


def test_gaps_of_single_interval():
    assert gaps([Interval(1, 5)]) == []


def test_gaps_clipped_to_window():
    holes = gaps([Interval(1, 3), Interval(8, 10)], within=Interval(0, 9))
    assert holes == [Interval(3, 8, False, False)]


def test_gaps_rejects_bad_window():
    with pytest.raises(IntervalError):
        gaps([Interval(1, 3)], within=(0, 5))  # type: ignore[arg-type]


# ------------------------------------------------------------------ subtract
def test_subtract_middle_splits_interval():
    pieces = subtract(Interval(1, 10), [Interval(4, 6)])
    assert pieces == [Interval(1, 4, True, False), Interval(6, 10, False, True)]


def test_subtract_left_edge():
    assert subtract(Interval(1, 10), [Interval(0, 5)]) == [Interval(5, 10, False, True)]


def test_subtract_right_edge():
    assert subtract(Interval(1, 10), [Interval(8, 20)]) == [Interval(1, 8, True, False)]


def test_subtract_full_cover_returns_nothing():
    assert subtract(Interval(1, 5), [Interval(0, 9)]) == []


def test_subtract_disjoint_cut_keeps_original():
    assert subtract(Interval(1, 5), [Interval(8, 9)]) == [Interval(1, 5)]


def test_subtract_multiple_cuts():
    pieces = subtract(Interval(0, 10), [Interval(1, 2), Interval(4, 5)])
    assert [str(piece) for piece in pieces] == [
        "[0, 1)", "(2, 4)", "(5, 10]",
    ]


def test_subtract_requires_interval_base():
    with pytest.raises(IntervalError):
        subtract((1, 5), [])  # type: ignore[arg-type]


# ------------------------------------------------------------------ points
def test_point_in_collection():
    windows = [Interval(1, 3), Interval(6, 8)]
    assert point_in(windows, 7) is True
    assert point_in(windows, 5) is False


def test_point_in_empty_collection():
    assert point_in([], 1) is False


# ------------------------------------------------------------------ dates
def test_from_dates_builds_interval():
    start = date(2026, 12, 12)
    span = from_dates(start, date(2026, 12, 20))
    assert span.length == timedelta(days=8)
    assert span.contains(date(2026, 12, 15))


def test_from_dates_rejects_mixed_types():
    with pytest.raises(IntervalError) as info:
        from_dates(date(2026, 1, 1), datetime(2026, 1, 2))  # type: ignore[arg-type]
    assert info.value.code == "BAD_TYPE"


def test_datetime_union_and_gaps():
    day = from_dates(datetime(2026, 12, 12, 9), datetime(2026, 12, 12, 17))
    lunch = from_dates(datetime(2026, 12, 12, 12), datetime(2026, 12, 12, 13))
    assert day.overlaps(lunch)
    assert total_length([day, lunch]) == timedelta(hours=8)


# ------------------------------------------------------------------ misc
def test_exports_expose_public_api():
    for name in ("Interval", "merge", "overlaps", "gaps", "subtract", "total_length"):
        assert name in EXPORTS


def test_interval_is_hashable():
    assert hash(Interval(1, 2)) == hash(Interval(1, 2))
    assert Interval(1, 2) != Interval(1, 3)


def test_float_endpoints():
    assert merge([Interval(0.5, 1.5), Interval(1.0, 2.0)]) == [Interval(0.5, 2.0)]


# ------------------------------------------------------------------ entry point
def test_module_runs_and_reports_pass_token():
    proc = subprocess.run(
        [sys.executable, "whisper_lang/stdlib/interval_lib.py"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "[9, 17]" in proc.stdout
    assert "8:30:00" in proc.stdout
