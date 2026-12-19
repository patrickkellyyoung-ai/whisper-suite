"""WHISP-300: std.datetime — dates, ISO parsing & durations.

Stdlib datetime support for Whisper programs: ``now_utc``/``now_local``
clocks, strict ISO-8601 parsing (date, datetime with optional fractional
seconds and ``Z``/offset zones; naive inputs are assumed UTC), ISO and
strftime-style formatting, day/hour/minute/second arithmetic, and
duration differences in seconds. All datetimes returned are
timezone-aware; invalid inputs raise ``DatetimeError`` (a ValueError).
"""
from __future__ import annotations

import re
import time as _time
from datetime import datetime, timedelta, timezone

_ISO_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?"
    r"(Z|[+-]\d{2}:?\d{2})?)?$")


class DatetimeError(ValueError):
    pass


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_local() -> datetime:
    return datetime.now().astimezone()


def _offset(tz_text: str | None) -> timezone:
    if not tz_text or tz_text == "Z":
        return timezone.utc
    sign = 1 if tz_text[0] == "+" else -1
    body = tz_text[1:].replace(":", "")
    hours, minutes = int(body[:2]), int(body[2:4]) if len(body) >= 4 else 0
    if hours > 23 or minutes > 59:
        raise DatetimeError(f"invalid UTC offset {tz_text!r}")
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def parse_iso(text: str) -> datetime:
    """Parse an ISO-8601 date/datetime. Naive inputs are assumed UTC."""
    if not isinstance(text, str) or not text.strip():
        raise DatetimeError(f"cannot parse ISO datetime from {text!r}")
    m = _ISO_RE.match(text.strip())
    if not m:
        raise DatetimeError(f"invalid ISO datetime: {text!r}")
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hour = int(m.group(4) or 0)
    minute = int(m.group(5) or 0)
    second = int(m.group(6) or 0)
    frac = m.group(7) or ""
    micro = int(frac.ljust(6, "0")) if frac else 0
    try:
        return datetime(year, month, day, hour, minute, second, micro,
                        tzinfo=_offset(m.group(8)))
    except ValueError as exc:
        raise DatetimeError(f"invalid ISO datetime {text!r}: {exc}") from exc


def format_iso(dt: datetime) -> str:
    """ISO-8601 text: seconds precision, ``Z`` for UTC, ±HH:MM otherwise."""
    if not isinstance(dt, datetime):
        raise DatetimeError(f"expected datetime, got {type(dt).__name__}")
    aware = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    base = aware.strftime("%Y-%m-%dT%H:%M:%S")
    if aware.microsecond:
        base += f".{aware.microsecond:06d}".rstrip("0")
    offset = aware.utcoffset() or timedelta(0)
    if offset == timedelta(0):
        return base + "Z"
    total = int(offset.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{base}{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}"


def format(dt: datetime, pattern: str | None = None) -> str:
    """Format with an ISO default or a strftime pattern (``%Y-%m-%d %H:%M``)."""
    if not isinstance(dt, datetime):
        raise DatetimeError(f"expected datetime, got {type(dt).__name__}")
    if pattern is None:
        return format_iso(dt)
    return dt.strftime(pattern)


def _require_dt(dt: datetime, what: str = "datetime") -> datetime:
    if not isinstance(dt, datetime):
        raise DatetimeError(f"expected {what}, got {type(dt).__name__}")
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def add_days(dt: datetime, days: float) -> datetime:
    return _require_dt(dt) + timedelta(days=float(days))


def add_hours(dt: datetime, hours: float) -> datetime:
    return _require_dt(dt) + timedelta(hours=float(hours))


def add_minutes(dt: datetime, minutes: float) -> datetime:
    return _require_dt(dt) + timedelta(minutes=float(minutes))


def add_seconds(dt: datetime, seconds: float) -> datetime:
    return _require_dt(dt) + timedelta(seconds=float(seconds))


def diff_seconds(a: datetime, b: datetime) -> float:
    """Seconds from ``b`` to ``a`` (a - b); aware/naive mix treated as UTC."""
    return (_require_dt(a) - _require_dt(b)).total_seconds()


def days_between(a: datetime, b: datetime) -> int:
    delta = _require_dt(a).date() - _require_dt(b).date()
    return delta.days


def is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def epoch_seconds(dt: datetime | None = None) -> float:
    return _require_dt(dt).timestamp() if dt is not None else _time.time()
