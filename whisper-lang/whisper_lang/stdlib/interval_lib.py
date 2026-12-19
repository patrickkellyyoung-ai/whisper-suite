"""Whisper stdlib: date and numeric interval algebra (WHISP-458).

Scheduling, billing windows, log retention and availability reports all reduce
to the same arithmetic: do two spans overlap, what is the union, where are the
gaps, how much time is actually covered.  This module implements that algebra
once, generically over anything comparable (``int``, ``float``, ``datetime``,
``date``), with explicit handling of endpoint inclusion.

An interval is a pair of endpoints plus two flags saying whether each end is
included.  The default is inclusive on both ends, which is what operators mean
by "from 09:00 to 17:00".  Half-open intervals (``[start, end)``) are available
for the cases where an adjacent interval must not touch.

Example
-------
>>> merge([Interval(1, 5), Interval(4, 9), Interval(20, 21)])
[Interval(1, 9), Interval(20, 21)]
>>> total_length([Interval(1, 5), Interval(4, 9)])
8

Errors raise :class:`IntervalError` carrying a stable ``code``.
"""

from __future__ import annotations

import os as _os
import sys as _sys

# Direct execution puts this directory on sys.path, where sibling modules such
# as ``collections.py`` shadow the standard library and break ``dataclasses``.
if __name__ == "__main__":
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _sys.path[:] = [entry for entry in _sys.path
                    if _os.path.abspath(entry or ".") != _here]

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "PASS_TOKEN",
    "IntervalError",
    "Interval",
    "merge",
    "overlaps",
    "intersection",
    "contains",
    "total_length",
    "gaps",
    "subtract",
    "point_in",
    "EXPORTS",
]

PASS_TOKEN = "WHISP-458 PASS"

Comparable = Any


class IntervalError(ValueError):
    """Misuse of the interval helpers.

    ``code`` is stable: BAD_RANGE, BAD_CLOSED, BAD_TYPE, BAD_POINT.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Interval:
    """A span from ``start`` to ``end`` with inclusive-endpoint flags."""

    start: Comparable
    end: Comparable
    closed_left: bool = True
    closed_right: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.closed_left, bool) or not isinstance(self.closed_right, bool):
            raise IntervalError("BAD_CLOSED", "closed flags must be booleans")
        try:
            backwards = self.end < self.start
        except TypeError as exc:
            raise IntervalError("BAD_TYPE", f"endpoints are not comparable: {exc}") from exc
        if backwards:
            raise IntervalError("BAD_RANGE", f"end {self.end!r} precedes start {self.start!r}")

    # -- shape -------------------------------------------------------------
    @property
    def empty(self) -> bool:
        """An interval is empty when both ends coincide and one is excluded."""
        return (self.start == self.end
                and not (self.closed_left and self.closed_right))

    @property
    def length(self) -> Any:
        """Span size: a timedelta for dates, otherwise the numeric difference."""
        if self.empty:
            return _zero_like(self.start)
        return self.end - self.start

    def with_closed(self, left: bool, right: bool) -> "Interval":
        return Interval(self.start, self.end, left, right)

    def __str__(self) -> str:  # pragma: no cover - display aid
        left = "[" if self.closed_left else "("
        right = "]" if self.closed_right else ")"
        return f"{left}{self.start}, {self.end}{right}"

    # -- relations ---------------------------------------------------------
    def contains(self, point: Comparable) -> bool:
        """True when ``point`` lies inside this span."""
        try:
            left = self.start <= point if self.closed_left else self.start < point
            right = point <= self.end if self.closed_right else point < self.end
        except TypeError as exc:
            raise IntervalError("BAD_POINT", f"point is not comparable: {exc}") from exc
        if self.empty:
            return False
        return left and right

    def overlaps(self, other: "Interval") -> bool:
        """True when the two spans share at least one point."""
        if not isinstance(other, Interval):
            raise IntervalError("BAD_TYPE", "expected an Interval")
        if self.empty or other.empty:
            return False
        if _less(self.end, other.start) or _less(other.end, self.start):
            return False
        if _ends_touch(self, other):
            return self.closed_right and other.closed_left
        if _ends_touch(other, self):
            return other.closed_right and self.closed_left
        return True

    def intersection(self, other: "Interval") -> Optional["Interval"]:
        """The shared span, or ``None`` when they do not overlap."""
        if not self.overlaps(other):
            return None
        if _le(self.start, other.start):
            start, start_closed = other.start, other.closed_left
        else:
            start, start_closed = self.start, self.closed_left
        if _le(self.end, other.end):
            end, end_closed = self.end, self.closed_right
        else:
            end, end_closed = other.end, other.closed_right
        if start == end:
            start_closed = start_closed and end_closed
            end_closed = start_closed
        return Interval(start, end, start_closed, end_closed)

    def union(self, other: "Interval") -> Optional["Interval"]:
        """The merged span, or ``None`` when they do not overlap or touch."""
        if not self.overlaps(other) and not touches(self, other):
            return None
        start = self if _le(self.start, other.start) else other
        end = self if _le(other.end, self.end) else other
        left_closed = start.closed_left
        if self.start == other.start:
            left_closed = self.closed_left or other.closed_left
        right_closed = end.closed_right
        if self.end == other.end:
            right_closed = self.closed_right or other.closed_right
        return Interval(start.start, end.end, left_closed, right_closed)


def _zero_like(value: Any) -> Any:
    try:
        return value - value
    except TypeError:  # pragma: no cover - comparable without subtraction
        return 0


def _less(a: Comparable, b: Comparable) -> bool:
    try:
        return a < b
    except TypeError as exc:
        raise IntervalError("BAD_TYPE", f"endpoints are not comparable: {exc}") from exc


def _le(a: Comparable, b: Comparable) -> bool:
    try:
        return a <= b
    except TypeError as exc:
        raise IntervalError("BAD_TYPE", f"endpoints are not comparable: {exc}") from exc


def _ends_touch(left: Interval, right: Interval) -> bool:
    return left.end == right.start and _le(left.start, right.start) and _le(right.start, left.end)


def touches(a: Interval, b: Interval) -> bool:
    """True when the spans meet at a single shared endpoint."""
    if a.empty or b.empty:
        return False
    if a.end == b.start:
        return a.closed_right and b.closed_left
    if b.end == a.start:
        return b.closed_right and a.closed_left
    return False


def merge(intervals: Iterable[Interval]) -> List[Interval]:
    """Sort and coalesce overlapping or touching intervals."""
    ordered = sorted(_checked(intervals), key=lambda item: (item.start, item.end))
    merged: List[Interval] = []
    for current in ordered:
        if current.empty:
            continue
        if not merged:
            merged.append(current)
            continue
        last = merged[-1]
        if last.overlaps(current) or touches(last, current):
            combined = last.union(current)
            merged[-1] = combined if combined is not None else current
        else:
            merged.append(current)
    return merged


def overlaps(a: Interval, b: Interval) -> bool:
    """Functional form of :meth:`Interval.overlaps`."""
    return a.overlaps(b)


def intersection(a: Interval, b: Interval) -> Optional[Interval]:
    """Functional form of :meth:`Interval.intersection`."""
    return a.intersection(b)


def contains(interval: Interval, point: Comparable) -> bool:
    """Functional form of :meth:`Interval.contains`."""
    return interval.contains(point)


def point_in(intervals: Iterable[Interval], point: Comparable) -> bool:
    """True when any interval in ``intervals`` contains ``point``."""
    return any(item.contains(point) for item in _checked(intervals))


def total_length(intervals: Iterable[Interval]) -> Any:
    """Covered length of the union, without double-counting overlaps."""
    merged = merge(intervals)
    if not merged:
        return 0
    total = _zero_like(merged[0].start)
    for item in merged:
        if not item.empty:
            total = total + item.length
    return total


def gaps(
    intervals: Iterable[Interval],
    within: Optional[Interval] = None,
) -> List[Interval]:
    """Uncovered spans between the merged intervals, optionally clipped."""
    merged = merge(intervals)
    holes: List[Interval] = []
    if within is not None:
        if not isinstance(within, Interval):
            raise IntervalError("BAD_TYPE", "within must be an Interval or None")
        merged = [clipped for clipped in (within.intersection(item) for item in merged)
                  if clipped is not None]
    for left, right in zip(merged, merged[1:]):
        if left.end == right.start and (left.closed_right or right.closed_left):
            continue
        holes.append(Interval(left.end, right.start, not left.closed_right,
                              not right.closed_left))
    return holes


def subtract(base: Interval, cuts: Iterable[Interval]) -> List[Interval]:
    """Remove every cut from ``base`` and return the remaining spans."""
    if not isinstance(base, Interval):
        raise IntervalError("BAD_TYPE", "base must be an Interval")
    remaining: List[Interval] = [base]
    for cut in _checked(cuts):
        next_remaining: List[Interval] = []
        for piece in remaining:
            if not piece.overlaps(cut):
                next_remaining.append(piece)
                continue
            shared = piece.intersection(cut)
            if shared is None:  # pragma: no cover - overlaps() guarantees one
                next_remaining.append(piece)
                continue
            if _less(piece.start, shared.start):
                next_remaining.append(
                    Interval(piece.start, shared.start, piece.closed_left,
                             not shared.closed_left)
                )
            if _less(shared.end, piece.end):
                next_remaining.append(
                    Interval(shared.end, piece.end, not shared.closed_right,
                             piece.closed_right)
                )
        remaining = next_remaining
    return [piece for piece in remaining if not piece.empty]


def _checked(intervals: Iterable[Interval]) -> List[Interval]:
    items = list(intervals)
    for item in items:
        if not isinstance(item, Interval):
            raise IntervalError("BAD_TYPE", f"expected Interval, got {type(item).__name__}")
    return items


# Convenience constructors for the two most common payload types.
def from_dates(start: date | datetime, end: date | datetime,
               *, closed_left: bool = True,
               closed_right: bool = True) -> Interval:
    """Build an interval from two dates; requires matching types."""
    if type(start) is not type(end):
        raise IntervalError("BAD_TYPE", "start and end must be the same date type")
    return Interval(start, end, closed_left, closed_right)


EXPORTS: Dict[str, Any] = {
    "Interval": Interval,
    "IntervalError": IntervalError,
    "merge": merge,
    "overlaps": overlaps,
    "intersection": intersection,
    "contains": contains,
    "point_in": point_in,
    "total_length": total_length,
    "gaps": gaps,
    "subtract": subtract,
    "touches": touches,
    "from_dates": from_dates,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Demo: merge windows, find gaps and subtract a maintenance slot."""
    windows = [Interval(9, 12), Interval(11, 17), Interval(20, 22)]
    print("windows:", [str(item) for item in windows])
    merged = merge(windows)
    print("merged:", [str(item) for item in merged])
    print("covered hours:", total_length(windows))
    print("gaps:", [str(item) for item in gaps(windows)])
    print("free after removing 10-11:", [str(item) for item in subtract(Interval(9, 17), [Interval(10, 11)])])

    start = datetime(2026, 12, 12, 9, 0)
    end = datetime(2026, 12, 12, 17, 30)
    day = from_dates(start, end)
    lunch = from_dates(datetime(2026, 12, 12, 12, 0), datetime(2026, 12, 12, 13, 0))
    print("workday hours:", day.length)
    print("overlaps lunch:", overlaps(day, lunch))
    print("productive:", [str(item) for item in subtract(day, [lunch])])

    assert merge([Interval(1, 5), Interval(4, 9)]) == [Interval(1, 9)]
    assert total_length([Interval(1, 5), Interval(4, 9)]) == 8
    assert not overlaps(Interval(1, 2, closed_right=False), Interval(2, 3))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
