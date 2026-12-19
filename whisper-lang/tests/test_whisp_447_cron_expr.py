"""Tests for the cron expression parser and next-run calculator (WHISP-447)."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.cron_expr import (  # noqa: E402
    EXPORTS,
    MACROS,
    PASS_TOKEN,
    CronError,
    CronSpec,
    describe,
    is_valid,
    matches,
    next_run,
    next_runs,
    parse,
)

SATURDAY = datetime(2026, 12, 12, 10, 7)


# ------------------------------------------------------------------ parsing
def test_wildcard_covers_every_value():
    spec = parse("* * * * *")
    assert spec.minutes == frozenset(range(0, 60))
    assert spec.hours == frozenset(range(0, 24))
    assert spec.days == frozenset(range(1, 32))
    assert spec.months == frozenset(range(1, 13))
    assert spec.weekdays == frozenset(range(0, 7))
    assert spec.dom_any and spec.dow_any


def test_single_values():
    spec = parse("5 4 3 2 1")
    assert spec.minutes == {5}
    assert spec.hours == {4}
    assert spec.days == {3}
    assert spec.months == {2}
    assert spec.weekdays == {1}


def test_lists():
    assert parse("1,2,3 * * * *").minutes == {1, 2, 3}


def test_ranges():
    assert parse("10-20 * * * *").minutes == frozenset(range(10, 21))


def test_full_range_step():
    assert parse("*/15 * * * *").minutes == {0, 15, 30, 45}


def test_range_with_step():
    assert parse("1-5/2 * * * *").minutes == {1, 3, 5}


def test_start_with_step_runs_to_end():
    assert parse("50/5 * * * *").minutes == {50, 55}


def test_wrapped_weekday_range():
    assert parse("* * * * FRI-MON").weekdays == {5, 6, 0, 1}


def test_wrapped_hour_range():
    assert parse("* 22-2 * * *").hours == {22, 23, 0, 1, 2}


def test_sunday_is_both_zero_and_seven():
    assert parse("0 0 * * 7").weekdays == {0}
    assert parse("0 0 * * 0").weekdays == {0}


def test_month_names_are_case_insensitive():
    assert parse("0 0 1 jan *").months == {1}
    assert parse("0 0 1 DEC *").months == {12}


def test_weekday_names():
    assert parse("0 0 * * mon").weekdays == {1}
    assert parse("0 0 * * SAT,sun").weekdays == {6, 0}


@pytest.mark.parametrize("macro", sorted(MACROS))
def test_every_macro_expands(macro):
    spec = parse(macro)
    assert isinstance(spec, CronSpec)
    assert spec.minutes and spec.hours


def test_daily_macro_normalises_to_expression():
    assert parse("@daily").normalized == "0 0 * * *"


def test_whitespace_is_tolerated():
    assert parse("  0   9  *  *  MON ").weekdays == {1}


# ------------------------------------------------------------------ errors
def test_unknown_macro_code():
    with pytest.raises(CronError) as info:
        parse("@sometimes")
    assert info.value.code == "BAD_MACRO"


def test_wrong_field_count_code():
    with pytest.raises(CronError) as info:
        parse("* * * *")
    assert info.value.code == "BAD_FIELD_COUNT"


def test_empty_expression_code():
    with pytest.raises(CronError) as info:
        parse("   ")
    assert info.value.code == "BAD_FIELD_COUNT"


def test_empty_field_code():
    with pytest.raises(CronError) as info:
        parse("1, * * * *")
    assert info.value.code == "BAD_SYNTAX"


def test_out_of_range_minute_code():
    with pytest.raises(CronError) as info:
        parse("60 * * * *")
    assert info.value.code == "OUT_OF_RANGE"


def test_out_of_range_weekday_code():
    with pytest.raises(CronError) as info:
        parse("* * * * 8")
    assert info.value.code == "OUT_OF_RANGE"


def test_zero_step_code():
    with pytest.raises(CronError) as info:
        parse("*/0 * * * *")
    assert info.value.code == "BAD_STEP"


def test_text_step_code():
    with pytest.raises(CronError) as info:
        parse("*/x * * * *")
    assert info.value.code == "BAD_STEP"


def test_invalid_value_code():
    with pytest.raises(CronError) as info:
        parse("abc * * * *")
    assert info.value.code == "BAD_VALUE"


def test_non_string_expression_rejected():
    with pytest.raises(CronError):
        parse(None)  # type: ignore[arg-type]


def test_error_carries_message():
    with pytest.raises(CronError) as info:
        parse("61 * * * *")
    assert "OUT_OF_RANGE" in str(info.value)


# ------------------------------------------------------------------ matching
def test_matches_exact_minute():
    assert matches("30 2 * * *", datetime(2026, 12, 12, 2, 30)) is True


def test_rejects_other_minute():
    assert matches("30 2 * * *", datetime(2026, 12, 12, 2, 31)) is False


def test_seconds_are_ignored():
    assert matches("30 2 * * *", datetime(2026, 12, 12, 2, 30, 45)) is True


def test_month_filter():
    assert matches("0 0 1 1 *", datetime(2026, 1, 1)) is True
    assert matches("0 0 1 1 *", datetime(2026, 2, 1)) is False


def test_day_of_month_only():
    spec = "0 0 15 * *"
    assert matches(spec, datetime(2026, 12, 15)) is True
    assert matches(spec, datetime(2026, 12, 16)) is False


def test_day_of_week_only():
    spec = "0 0 * * MON"
    assert matches(spec, datetime(2026, 12, 14)) is True  # Monday
    assert matches(spec, datetime(2026, 12, 15)) is False


def test_restricted_dom_and_dow_use_or_semantics():
    spec = "0 0 1 * MON"
    assert matches(spec, datetime(2026, 12, 14)) is True   # Monday, not the 1st
    assert matches(spec, datetime(2027, 2, 1)) is True      # the 1st, not Monday
    assert matches(spec, datetime(2026, 12, 15)) is False


def test_matches_accepts_spec_object():
    spec = parse("0 0 * * *")
    assert matches(spec, datetime(2026, 12, 12)) is True


def test_matches_rejects_bad_moment():
    with pytest.raises(CronError):
        matches("* * * * *", "2026-12-12")  # type: ignore[arg-type]


# ------------------------------------------------------------------ next runs
def test_next_run_is_strictly_after():
    moment = datetime(2026, 12, 12, 10, 15)
    assert next_run("*/15 * * * *", after=moment) == datetime(2026, 12, 12, 10, 30)


def test_next_run_zeroes_seconds():
    result = next_run("0 0 * * *", after=datetime(2026, 12, 12, 10, 7, 42, 123))
    assert result == datetime(2026, 12, 13, 0, 0)
    assert result.second == 0 and result.microsecond == 0


def test_next_quarter_hour():
    assert next_run("*/15 * * * *", after=SATURDAY) == datetime(2026, 12, 12, 10, 15)


def test_next_daily_crosses_midnight():
    assert next_run("30 2 * * *", after=SATURDAY) == datetime(2026, 12, 13, 2, 30)


def test_next_weekday_run():
    result = next_run("0 9 * * MON", after=SATURDAY)
    assert result == datetime(2026, 12, 14, 9, 0)
    assert result.weekday() == 0


def test_next_run_skips_to_next_month():
    assert next_run("0 0 1 * *", after=SATURDAY) == datetime(2027, 1, 1)


def test_next_run_handles_leap_day():
    assert next_run("0 0 29 2 *", after=SATURDAY) == datetime(2028, 2, 29)


def test_impossible_expression_returns_none():
    assert next_run("0 0 30 2 *", after=SATURDAY) is None


def test_next_run_preserves_timezone():
    moment = datetime(2026, 12, 12, 10, 7, tzinfo=timezone.utc)
    result = next_run("0 * * * *", after=moment)
    assert result.tzinfo is timezone.utc
    assert result == datetime(2026, 12, 12, 11, 0, tzinfo=timezone.utc)


def test_next_run_accepts_spec():
    spec = parse("@hourly")
    assert next_run(spec, after=SATURDAY) == datetime(2026, 12, 12, 11, 0)


def test_next_runs_returns_increasing_sequence():
    runs = next_runs("*/15 * * * *", 3, after=SATURDAY)
    assert [moment.strftime("%H:%M") for moment in runs] == ["10:15", "10:30", "10:45"]
    assert runs == sorted(runs)
    assert len(set(runs)) == 3


def test_next_runs_zero_count():
    assert next_runs("* * * * *", 0, after=SATURDAY) == []


def test_next_runs_stops_when_impossible():
    assert next_runs("0 0 31 2 *", 5, after=SATURDAY) == []


def test_next_runs_rejects_negative_count():
    with pytest.raises(CronError):
        next_runs("* * * * *", -1, after=SATURDAY)


def test_next_run_rejects_bad_input_type():
    with pytest.raises(CronError):
        next_run(123, after=SATURDAY)  # type: ignore[arg-type]


def test_consecutive_next_runs_are_strictly_increasing_for_busy_schedule():
    cursor = SATURDAY
    previous = None
    for _ in range(20):
        cursor = next_run("* * * * *", after=cursor)
        assert cursor is not None
        if previous is not None:
            assert cursor - previous == timedelta(minutes=1)
        previous = cursor


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize("expression", ["* * * * *", "*/5 * * * *", "0 9 * * MON",
                                        "@weekly", "1-5/2 0 * JAN-MAR *"])
def test_is_valid_true(expression):
    assert is_valid(expression) is True


@pytest.mark.parametrize("expression", ["", "* * *", "61 * * * *", "@nope"])
def test_is_valid_false(expression):
    assert is_valid(expression) is False


def test_describe_time_only():
    assert describe("*/15 * * * *").startswith("at minutes")


def test_describe_weekday_and_month():
    text = describe("0 9 * * MON")
    assert "09:00" in text and "MON" in text


def test_describe_daily():
    assert describe("@daily") == "at 00:00"


def test_normalized_round_trips_through_parse():
    for expression in ("* * * * *", "*/15 * * * *", "0 9 * * 1", "30 2 * * *"):
        spec = parse(expression)
        assert parse(spec.normalized).minutes == spec.minutes


def test_spec_is_hashable_immutable():
    spec = parse("@hourly")
    assert hash(spec) == hash(parse("@hourly"))


def test_exports_expose_the_public_api():
    for name in ("parse", "is_valid", "matches", "next_run", "next_runs", "describe"):
        assert name in EXPORTS and callable(EXPORTS[name])


def test_exports_error_type_is_the_module_error():
    assert EXPORTS["CronError"] is CronError


# ------------------------------------------------------------------ entry point
def test_module_runs_and_reports_pass_token():
    proc = subprocess.run(
        [sys.executable, "-m", "whisper_lang.stdlib.cron_expr"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "2028-02-29" in proc.stdout
    assert "never" in proc.stdout
