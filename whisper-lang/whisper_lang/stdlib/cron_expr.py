"""Whisper stdlib: cron expression parsing and next-run calculation (WHISP-447).

Schedulers inside Whisper programs need the same five-field cron syntax every
operator already knows, plus a reliable answer to "when does this fire next?".
This module implements both, with no third-party dependency and no eval.

Supported syntax
----------------
The classic five fields::

    minute  hour  day-of-month  month  day-of-week
    0-59    0-23  1-31          1-12   0-7  (0 and 7 are Sunday)

Each field accepts ``*``, a single value, ``a-b`` ranges, ``a,b,c`` lists,
steps (``*/5``, ``1-30/2``, ``5/10``) and month/day names (``JAN``-``DEC``,
``SUN``-``SAT``, case-insensitive).  Ranges may wrap, so ``FRI-MON`` and
``22-2`` mean what an operator expects.  The macros ``@hourly``, ``@daily``,
``@midnight``, ``@weekly``, ``@monthly`` and ``@yearly``/``@annually`` expand to
their standard expressions.

Day matching follows Vixie cron: when **both** day-of-month and day-of-week are
restricted the day matches if *either* does; when only one is restricted that
one decides.

Example
-------
>>> spec = parse("*/15 * * * *")
>>> next_run(spec, after=datetime(2026, 12, 12, 10, 7)).strftime("%H:%M")
'10:15'

Errors raise :class:`CronError` with a stable ``code`` so callers can branch on
the failure without matching message text.
"""

from __future__ import annotations

import os as _os
import sys as _sys

# When this file is executed directly (``python cron_expr.py``) the script's own
# directory becomes ``sys.path[0]``, where sibling modules such as
# ``collections.py`` shadow the standard library and break the import chain of
# ``dataclasses``/``enum``.  Only in that direct-execution case, drop the
# directory from the search path; normal imports are untouched.
if __name__ == "__main__":
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _sys.path[:] = [
        entry for entry in _sys.path
        if _os.path.abspath(entry or ".") != _here
    ]

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "PASS_TOKEN",
    "CronError",
    "CronSpec",
    "FIELDS",
    "MACROS",
    "MONTH_NAMES",
    "WEEKDAY_NAMES",
    "parse",
    "is_valid",
    "matches",
    "next_run",
    "next_runs",
    "describe",
    "EXPORTS",
]

PASS_TOKEN = "WHISP-447 PASS"

MINUTE_RANGE = (0, 59)
HOUR_RANGE = (0, 23)
DAY_RANGE = (1, 31)
MONTH_RANGE = (1, 12)
WEEKDAY_RANGE = (0, 7)

MONTH_NAMES = {
    name: index
    for index, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
         "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
        start=1,
    )
}
WEEKDAY_NAMES = {
    name: index
    for index, name in enumerate(("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"))
}

MACROS = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}

FIELDS = ("minute", "hour", "day", "month", "weekday")

# How far ahead next_run is willing to search (covers every real expression,
# and terminates quickly for impossible ones such as "0 0 31 2 *").
_HORIZON_DAYS = 366 * 8

CronValue = Union["CronSpec", str]


class CronError(ValueError):
    """Invalid cron input. ``code`` is stable: BAD_MACRO, BAD_FIELD_COUNT,
    EMPTY_FIELD, BAD_SYNTAX, OUT_OF_RANGE, BAD_STEP, BAD_VALUE.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _error(code: str, message: str) -> CronError:
    return CronError(code, message)


@dataclass(frozen=True)
class CronSpec:
    """A parsed cron expression."""

    expression: str
    minutes: FrozenSet[int]
    hours: FrozenSet[int]
    days: FrozenSet[int]
    months: FrozenSet[int]
    weekdays: FrozenSet[int]
    dom_any: bool = False
    dow_any: bool = False

    @property
    def normalized(self) -> str:
        return " ".join(
            _render_field(values, bounds)
            for values, bounds in (
                (self.minutes, MINUTE_RANGE),
                (self.hours, HOUR_RANGE),
                (self.days, DAY_RANGE),
                (self.months, MONTH_RANGE),
                (self.weekdays, (0, 6)),
            )
        )

    def day_matches(self, moment: datetime) -> bool:
        dom_ok = moment.day in self.days
        dow_ok = ((moment.weekday() + 1) % 7) in self.weekdays
        if self.dom_any and self.dow_any:
            return True
        if self.dom_any:
            return dow_ok
        if self.dow_any:
            return dom_ok
        return dom_ok or dow_ok

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.expression


def _render_field(values: FrozenSet[int], bounds: Tuple[int, int]) -> str:
    low, high = bounds
    if values == frozenset(range(low, high + 1)):
        return "*"
    return ",".join(str(value) for value in sorted(values))


def _field_bounds(name: str) -> Tuple[int, int]:
    return {
        "minute": MINUTE_RANGE,
        "hour": HOUR_RANGE,
        "day": DAY_RANGE,
        "month": MONTH_RANGE,
        "weekday": WEEKDAY_RANGE,
    }[name]


def _field_names(name: str) -> Dict[str, int]:
    if name == "month":
        return MONTH_NAMES
    if name == "weekday":
        return WEEKDAY_NAMES
    return {}


def _parse_value(text: str, name: str, names: Dict[str, int]) -> int:
    raw = text.strip().upper()
    if not raw:
        raise _error("BAD_VALUE", f"empty value in {name} field")
    if raw in names:
        return names[raw]
    if not raw.lstrip("-").isdigit():
        raise _error("BAD_VALUE", f"invalid {name} value {text!r}")
    return int(raw)


def _expand_field(text: str, name: str) -> FrozenSet[int]:
    low, high = _field_bounds(name)
    names = _field_names(name)
    if not text.strip():
        raise _error("EMPTY_FIELD", f"the {name} field is empty")
    values: set[int] = set()
    for piece in text.split(","):
        chunk = piece.strip()
        if not chunk:
            raise _error("BAD_SYNTAX", f"empty list element in {name} field {text!r}")
        step = 1
        if "/" in chunk:
            base, _, step_text = chunk.partition("/")
            if not step_text.strip().isdigit():
                raise _error("BAD_STEP", f"invalid step {step_text!r} in {name} field")
            step = int(step_text)
            if step <= 0:
                raise _error("BAD_STEP", f"step must be positive in {name} field")
            chunk = base.strip() or "*"
        if chunk == "*":
            start, end = low, high
        elif "-" in chunk.lstrip("-"):
            first, _, second = chunk.partition("-")
            start = _parse_value(first, name, names)
            end = _parse_value(second, name, names)
        else:
            start = _parse_value(chunk, name, names)
            end = high if step > 1 else start
        for value in (start, end):
            if not low <= value <= high:
                raise _error(
                    "OUT_OF_RANGE",
                    f"{name} value {value} outside {low}-{high} in {text!r}",
                )
        width = high - low + 1
        if start <= end:
            span = range(start, end + 1)
        else:  # wrap-around range such as FRI-MON or 22-2
            span = range(start, high + 1)
            span = list(span) + list(range(low, end + 1))
        for index, value in enumerate(span):
            if index % step == 0:
                values.add(value)
    if not values:
        raise _error("EMPTY_FIELD", f"the {name} field matched nothing: {text!r}")
    if name == "weekday" and 7 in values:
        values.discard(7)
        values.add(0)
    return frozenset(values)


def parse(expression: str) -> CronSpec:
    """Parse a five-field expression or a ``@macro`` into a :class:`CronSpec`."""
    if not isinstance(expression, str):
        raise _error("BAD_VALUE", "expression must be a string")
    text = " ".join(expression.split())
    if not text:
        raise _error("BAD_FIELD_COUNT", "empty expression")
    lowered = text.lower()
    if lowered.startswith("@"):
        if lowered not in MACROS:
            raise _error("BAD_MACRO", f"unknown macro {expression!r}")
        text = MACROS[lowered]
    parts = text.split(" ")
    if len(parts) != 5:
        raise _error(
            "BAD_FIELD_COUNT",
            f"expected 5 fields, got {len(parts)} in {expression!r}",
        )
    minute, hour, day, month, weekday = parts
    days = _expand_field(day, "day")
    weekdays = _expand_field(weekday, "weekday")
    return CronSpec(
        expression=" ".join(parts),
        minutes=_expand_field(minute, "minute"),
        hours=_expand_field(hour, "hour"),
        days=days,
        months=_expand_field(month, "month"),
        weekdays=weekdays,
        dom_any=day.strip() == "*",
        dow_any=weekday.strip() == "*",
    )


def _as_spec(value: CronValue) -> CronSpec:
    if isinstance(value, CronSpec):
        return value
    if isinstance(value, str):
        return parse(value)
    raise _error("BAD_VALUE", "expected a CronSpec or a cron string")


def is_valid(expression: str) -> bool:
    """True when ``expression`` parses; never raises."""
    try:
        parse(expression)
    except CronError:
        return False
    return True


def matches(value: CronValue, moment: datetime) -> bool:
    """True when ``moment`` falls on a matching minute (seconds ignored)."""
    spec = _as_spec(value)
    if not isinstance(moment, datetime):
        raise _error("BAD_VALUE", "moment must be a datetime")
    if moment.month not in spec.months:
        return False
    if not spec.day_matches(moment):
        return False
    return moment.hour in spec.hours and moment.minute in spec.minutes


def _ceil_to_minute(moment: datetime) -> datetime:
    floored = moment.replace(second=0, microsecond=0)
    if floored <= moment:
        return floored + timedelta(minutes=1)
    return floored


def _next_day_start(moment: datetime) -> datetime:
    start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return start + timedelta(days=1)


def next_run(
    value: CronValue,
    after: Optional[datetime] = None,
) -> Optional[datetime]:
    """First matching minute strictly after ``after`` (UTC now by default).

    Returns ``None`` when nothing matches within roughly eight years, which is
    what an impossible expression such as ``0 0 31 2 *`` looks like.
    """
    spec = _as_spec(value)
    reference = after if after is not None else datetime.now(timezone.utc)
    if not isinstance(reference, datetime):
        raise _error("BAD_VALUE", "after must be a datetime or None")
    candidate = _ceil_to_minute(reference)
    hours = sorted(spec.hours)
    minutes = sorted(spec.minutes)
    for _ in range(_HORIZON_DAYS):
        if candidate.month not in spec.months or not spec.day_matches(candidate):
            candidate = _next_day_start(candidate)
            continue
        hour_index = bisect_left(hours, candidate.hour)
        while hour_index < len(hours):
            hour = hours[hour_index]
            start_minute = candidate.minute if hour == candidate.hour else 0
            minute_index = bisect_left(minutes, start_minute)
            if minute_index < len(minutes):
                return candidate.replace(
                    hour=hour, minute=minutes[minute_index], second=0, microsecond=0
                )
            hour_index += 1
        candidate = _next_day_start(candidate)
    return None


def next_runs(value: CronValue, count: int, after: Optional[datetime] = None) -> List[datetime]:
    """Return the next ``count`` firing times, in order."""
    if count < 0:
        raise _error("BAD_VALUE", "count must be >= 0")
    spec = _as_spec(value)
    reference = after if after is not None else datetime.now(timezone.utc)
    found: List[datetime] = []
    cursor = reference
    for _ in range(count):
        upcoming = next_run(spec, after=cursor)
        if upcoming is None:
            break
        found.append(upcoming)
        cursor = upcoming
    return found


def _fmt_time(hours: Iterable[int], minutes: Iterable[int]) -> str:
    hour_list, minute_list = sorted(set(hours)), sorted(set(minutes))
    if hour_list == list(range(24)) and minute_list == [0]:
        return "every hour"
    if len(minute_list) == 1 and len(hour_list) == 1:
        return f"at {hour_list[0]:02d}:{minute_list[0]:02d}"
    if len(minute_list) == 1:
        return "at minute {0:02d} past hours {1}".format(
            minute_list[0], ",".join(str(h) for h in hour_list[:4])
        )
    if len(hour_list) == 1:
        return "at minutes {0} of hour {1}".format(
            ",".join(str(m) for m in minute_list[:4]), hour_list[0]
        )
    return "at minutes {0} of hours {1}".format(
        ",".join(str(m) for m in minute_list[:4]),
        ",".join(str(h) for h in hour_list[:4]),
    )


def describe(value: CronValue) -> str:
    """A short human summary, useful in ``whisper status`` style output."""
    spec = _as_spec(value)
    parts: List[str] = []
    if spec.minutes == frozenset(range(0, 60)) and spec.hours == frozenset(range(0, 24)):
        parts.append("every minute")
    else:
        parts.append(_fmt_time(spec.hours, spec.minutes))
    if not spec.dom_any or not spec.dow_any:
        if not spec.dom_any:
            parts.append("on days " + ",".join(str(d) for d in sorted(spec.days)))
        if not spec.dow_any:
            reverse = {index: name for name, index in WEEKDAY_NAMES.items()}
            parts.append("on " + ",".join(reverse[d] for d in sorted(spec.weekdays)))
    if spec.months != frozenset(range(1, 13)):
        reverse_month = {index: name for name, index in MONTH_NAMES.items()}
        parts.append("in " + ",".join(reverse_month[m] for m in sorted(spec.months)))
    return "; ".join(parts)


EXPORTS: Dict[str, Any] = {
    "parse": parse,
    "is_valid": is_valid,
    "matches": matches,
    "next_run": next_run,
    "next_runs": next_runs,
    "describe": describe,
    "CronError": CronError,
    "CronSpec": CronSpec,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Demo: parse a few expressions and print their next runs."""
    start = datetime(2026, 12, 12, 10, 7, 0)
    samples = (
        "*/15 * * * *",
        "30 2 * * *",
        "0 9 * * MON",
        "@weekly",
        "0 0 29 2 *",
        "0 0 31 2 *",
    )
    print(f"reference: {start.isoformat()}")
    for expression in samples:
        spec = parse(expression)
        upcoming = next_run(spec, after=start)
        stamp = upcoming.strftime("%Y-%m-%d %H:%M") if upcoming else "never"
        print(f"{expression:15} -> {stamp:20} {describe(spec)}")
    quarter = parse("*/15 * * * *")
    assert next_run(quarter, after=start) == datetime(2026, 12, 12, 10, 15)
    assert next_run("0 0 31 2 *", after=start) is None
    assert is_valid("0 9 * * MON") and not is_valid("61 * * * *")
    print("next three quarter-hours:",
          [moment.strftime("%H:%M") for moment in next_runs(quarter, 3, after=start)])
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
