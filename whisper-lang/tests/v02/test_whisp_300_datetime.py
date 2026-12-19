"""WHISP-300 acceptance: ISO round-trips and timezone arithmetic."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.datetime_lib import (  # noqa: E402
    DatetimeError,
    add_days,
    add_hours,
    add_minutes,
    add_seconds,
    days_between,
    diff_seconds,
    epoch_seconds,
    format,
    format_iso,
    is_leap_year,
    now_local,
    now_utc,
    parse_iso,
)


def test_now_utc_and_local_are_aware_and_current():
    u = now_utc()
    assert u.tzinfo is not None and u.utcoffset() == timedelta(0)
    assert abs((datetime.now(timezone.utc) - u).total_seconds()) < 5
    loc = now_local()
    assert loc.tzinfo is not None
    assert abs(diff_seconds(loc, u)) < 5  # same instant, different zone display


def test_iso_round_trips():
    for text in ("2026-01-15", "2026-01-15T12:30:45Z", "2026-01-15T12:30:45.123456Z",
                 "2026-01-15T12:30:45+05:30", "2026-01-15T12:30:45-08:00",
                 "2024-02-29T23:59:59Z"):
        dt = parse_iso(text)
        again = parse_iso(format_iso(dt))
        assert again == dt, text
        assert diff_seconds(again, dt) == 0.0


def test_timezone_offsets_same_instant():
    a = parse_iso("2026-06-01T12:00:00+02:00")
    b = parse_iso("2026-06-01T10:00:00Z")
    assert diff_seconds(a, b) == 0.0
    assert format_iso(a).endswith("+02:00")
    assert format_iso(b).endswith("Z")
    c = parse_iso("2026-06-01T05:00:00-05:00")
    assert diff_seconds(c, b) == 0.0


def test_naive_assumed_utc_and_space_separator():
    dt = parse_iso("2026-03-01 08:00:00")
    assert dt.tzinfo is not None and dt.utcoffset() == timedelta(0)
    assert format_iso(dt) == "2026-03-01T08:00:00Z"
    dt2 = parse_iso("2026-03-01T08:00")  # minutes-only time
    assert (dt2.hour, dt2.minute, dt2.second) == (8, 0, 0)


def test_add_and_diff_arithmetic():
    start = parse_iso("2026-01-31T00:00:00Z")
    assert format_iso(add_days(start, 1)) == "2026-02-01T00:00:00Z"
    assert format_iso(add_days(start, 30)) == "2026-03-02T00:00:00Z"
    assert diff_seconds(add_hours(start, 2.5), start) == 9000.0
    assert diff_seconds(add_minutes(start, 90), start) == 5400.0
    assert diff_seconds(add_seconds(start, -30), start) == -30.0
    assert days_between(parse_iso("2026-03-02T00:00:00Z"), start) == 30
    assert days_between(start, parse_iso("2026-03-02T00:00:00Z")) == -30
    # Leap boundaries: 2024 is leap, 2026 is not.
    assert is_leap_year(2024) and not is_leap_year(2026) and not is_leap_year(1900)
    assert is_leap_year(2000)
    assert format_iso(add_days(parse_iso("2024-02-28T00:00:00Z"), 1)) == "2024-02-29T00:00:00Z"
    assert format_iso(add_days(parse_iso("2026-02-28T00:00:00Z"), 1)) == "2026-03-01T00:00:00Z"


def test_format_patterns_and_epoch():
    dt = parse_iso("2026-01-02T03:04:05Z")
    assert format(dt) == "2026-01-02T03:04:05Z"
    assert format(dt, "%Y/%m/%d %H:%M") == "2026/01/02 03:04"
    assert abs(epoch_seconds(dt) - 1767323045.0) < 0.001
    assert epoch_seconds() > 0


@pytest.mark.parametrize("bad", ["", "not-a-date", "2026-13-01", "2026-02-30",
                                 "2026-01-01T25:00:00Z", "2026/01/01", 12345, None])
def test_invalid_inputs_raise_typed(bad):
    with pytest.raises(DatetimeError):
        parse_iso(bad)
    with pytest.raises(DatetimeError):
        format_iso("not-a-datetime")  # type: ignore[arg-type]
    with pytest.raises(DatetimeError):
        add_days("2026-01-01", 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: ISO round-trips exact; timezone arithmetic correct across offsets and leap boundaries")
        print("WHISP-300 PASS: std.datetime dates, ISO parsing & durations")
    raise SystemExit(rc)
