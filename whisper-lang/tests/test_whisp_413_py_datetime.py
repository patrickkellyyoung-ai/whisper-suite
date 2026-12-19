"""WHISP-413 acceptance: Decimal exactness and DateTime conversion policies."""
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_datetime import (  # noqa: E402
    DateTimeBridgeError, date_to_datetime, decimal_to_float, decimal_to_int,
    decimal_to_str, epoch_seconds, from_whisper_datetime, from_whisper_decimal,
    timedelta_to_seconds, to_iso_z, to_whisper_datetime, to_whisper_decimal,
    to_whisper_timedelta,
)


def test_decimal_identity_and_exact_sources():
    dec = Decimal("1.10")
    assert to_whisper_decimal(dec) is dec  # identity, scale preserved
    assert decimal_to_str(dec) == "1.10"
    assert to_whisper_decimal(42) == Decimal(42)
    assert to_whisper_decimal("0.1") + to_whisper_decimal("0.2") == Decimal("0.3")
    assert from_whisper_decimal(dec) is dec
    assert decimal_to_int(Decimal("42.0")) == 42
    assert decimal_to_float(Decimal("2.5")) == 2.5


def test_decimal_float_refusal_and_overflow():
    with pytest.raises(DateTimeBridgeError, match="lossy float"):
        to_whisper_decimal(0.1)
    assert to_whisper_decimal(0.1, allow_float=True) == Decimal("0.1")
    with pytest.raises(DateTimeBridgeError):
        to_whisper_decimal(True)
    with pytest.raises(DateTimeBridgeError):
        to_whisper_decimal("not-a-number")
    with pytest.raises(DateTimeBridgeError, match="not integral"):
        decimal_to_int(Decimal("1.5"))
    with pytest.raises(DateTimeBridgeError, match="overflows"):
        decimal_to_float(Decimal("1e999"))
    with pytest.raises(DateTimeBridgeError):
        from_whisper_decimal(3.14)


def test_datetime_aware_passthrough_and_naive_policies():
    aware = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    assert to_whisper_datetime(aware) is aware  # untouched
    naive = datetime(2026, 1, 2, 3, 4, 5)
    utc = to_whisper_datetime(naive)
    assert utc.tzinfo is not None and utc.utcoffset() == timedelta(0)
    assert (utc.hour, utc.minute) == (3, 4)
    with pytest.raises(DateTimeBridgeError, match="naive"):
        to_whisper_datetime(naive, naive="error")
    local = to_whisper_datetime(naive, naive="local")
    assert local.tzinfo is not None
    with pytest.raises(DateTimeBridgeError):
        to_whisper_datetime(naive, naive="sometimes")


def test_datetime_sources_date_epoch_iso():
    midnight = to_whisper_datetime(date(2026, 2, 3))
    assert (midnight.hour, midnight.minute, midnight.second) == (0, 0, 0)
    assert midnight.tzinfo is not None
    assert date_to_datetime(date(2024, 2, 29)).day == 29

    epoch = to_whisper_datetime(1767323045)
    assert to_iso_z(epoch) == "2026-01-02T03:04:05Z"
    assert epoch_seconds(epoch) == 1767323045.0
    assert epoch_seconds("2026-01-02T03:04:05Z") == 1767323045.0

    parsed = to_whisper_datetime("2026-06-01T12:00:00+02:00")
    assert to_iso_z(parsed) == "2026-06-01T12:00:00+02:00"
    assert epoch_seconds(parsed) == epoch_seconds("2026-06-01T10:00:00Z")

    with pytest.raises(DateTimeBridgeError):
        to_whisper_datetime("not a date")
    with pytest.raises(DateTimeBridgeError):
        to_whisper_datetime(True)
    with pytest.raises(DateTimeBridgeError):
        to_whisper_datetime(float("nan"))


def test_from_whisper_datetime_and_timedelta():
    aware = from_whisper_datetime("2026-01-01T00:00:00Z")
    assert aware.tzinfo is not None
    td = to_whisper_timedelta(90, unit="minutes")
    assert timedelta_to_seconds(td) == 5400.0
    assert to_whisper_timedelta(td) is td
    assert to_whisper_timedelta(2, unit="days").days == 2
    with pytest.raises(DateTimeBridgeError):
        to_whisper_timedelta("soon")
    with pytest.raises(DateTimeBridgeError):
        timedelta_to_seconds(90)  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Decimal exact (float refused by default); DateTime policies & round-trips exact")
        print("WHISP-413 PASS: Whisper `Decimal`/`DateTime` <-> Python stdlib conversion")
    raise SystemExit(rc)
