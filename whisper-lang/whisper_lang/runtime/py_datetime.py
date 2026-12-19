"""WHISP-413: Whisper `Decimal`/`DateTime` <-> Python stdlib conversion.

Whisper Decimal values *are* ``decimal.Decimal`` (see
``vm.numbers_v2`` numeric literals), and Whisper datetimes ride the
aware-datetime layer of ``std.datetime``. This bridge makes the
conversions exact and explicit where it matters:

* Decimal: ``int``/``str`` convert exactly (scale preserved,
  ``"1.10"`` stays ``1.10``); ``float`` is refused by default because
  binary floats cannot be represented exactly — ``allow_float=True``
  goes through ``str(float)`` and the loss is documented in the
  result. ``decimal_to_float`` refuses results that overflow to
  infinity from finite inputs.
* DateTime: aware datetimes pass through untouched; naive inputs
  follow an explicit policy (``naive="utc"`` default, ``"local"``,
  or ``"error"``); ``date`` values become midnight-UTC datetimes;
  epoch seconds and ISO strings (via ``std.datetime``) round-trip.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation

from whisper_lang.stdlib.datetime_lib import DatetimeError, parse_iso


class DateTimeBridgeError(ValueError):
    pass


# -- Decimal ------------------------------------------------------------------------

def to_whisper_decimal(value, *, allow_float: bool = False) -> Decimal:
    """Python number/str -> Decimal, exactly (float only on request)."""
    if isinstance(value, Decimal):
        return value  # identity: already a Whisper Decimal
    if isinstance(value, bool):
        raise DateTimeBridgeError(f"bool is not a Decimal value: {value!r}")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        try:
            return Decimal(value.strip())
        except InvalidOperation as exc:
            raise DateTimeBridgeError(f"invalid Decimal string {value!r}: {exc}") from exc
    if isinstance(value, float):
        if not allow_float:
            raise DateTimeBridgeError(
                f"refusing lossy float -> Decimal conversion of {value!r}; "
                f"pass allow_float=True to use str(float) semantics, "
                f"or pass a str/int for an exact value")
        if math.isnan(value) or math.isinf(value):
            raise DateTimeBridgeError(f"non-finite float has no Decimal value: {value!r}")
        return Decimal(str(value))
    raise DateTimeBridgeError(
        f"cannot convert {type(value).__name__} to Decimal: {value!r}")


def from_whisper_decimal(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    raise DateTimeBridgeError(
        f"expected Whisper Decimal, got {type(value).__name__}: {value!r}")


def decimal_to_str(value) -> str:
    """Exact Decimal string form (scale preserved: 1.10 -> '1.10')."""
    return format(from_whisper_decimal(value), "f")


def decimal_to_int(value) -> int:
    """Exact int conversion; refuses fractional values."""
    dec = from_whisper_decimal(value)
    if dec != dec.to_integral_value():
        raise DateTimeBridgeError(f"Decimal {dec} is not integral; refusing lossy int conversion")
    return int(dec)


def decimal_to_float(value) -> float:
    dec = from_whisper_decimal(value)
    result = float(dec)
    if math.isinf(result) and dec.is_finite():
        raise DateTimeBridgeError(f"Decimal {dec} overflows float64")
    return result


# -- DateTime ------------------------------------------------------------------------

def _apply_naive_policy(dt: datetime, naive: str, what: str) -> datetime:
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        return dt
    if naive == "utc":
        return dt.replace(tzinfo=timezone.utc)
    if naive == "local":
        return dt.astimezone()
    if naive == "error":
        raise DateTimeBridgeError(
            f"{what} is a naive datetime; pass naive='utc'/'local' or use an aware value")
    raise DateTimeBridgeError(f"naive policy must be utc|local|error, got {naive!r}")


def to_whisper_datetime(value, *, naive: str = "utc") -> datetime:
    """Python datetime/date/epoch/ISO-str -> aware Whisper datetime."""
    if isinstance(value, datetime):  # before date: datetime subclasses it
        return _apply_naive_policy(value, naive, "input")
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if isinstance(value, bool):
        raise DateTimeBridgeError(f"bool is not a datetime/epoch value: {value!r}")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise DateTimeBridgeError(f"non-finite epoch seconds: {value!r}")
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError) as exc:
            raise DateTimeBridgeError(f"epoch seconds out of range: {value!r}") from exc
    if isinstance(value, str):
        try:
            return parse_iso(value)
        except DatetimeError as exc:
            raise DateTimeBridgeError(str(exc)) from exc
    raise DateTimeBridgeError(
        f"cannot convert {type(value).__name__} to datetime: {value!r}")


def from_whisper_datetime(value, *, naive: str = "utc") -> datetime:
    """Whisper datetime value -> aware Python ``datetime``."""
    if isinstance(value, datetime):
        return _apply_naive_policy(value, naive, "Whisper datetime")
    return to_whisper_datetime(value, naive=naive)


def to_iso_z(value) -> str:
    """Aware datetime -> ISO string with Z/±HH:MM suffix (std.datetime)."""
    from whisper_lang.stdlib.datetime_lib import format_iso
    return format_iso(to_whisper_datetime(value))


def epoch_seconds(value) -> float:
    return to_whisper_datetime(value).timestamp()


def date_to_datetime(value: date) -> datetime:
    if isinstance(value, datetime):
        return to_whisper_datetime(value)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    raise DateTimeBridgeError(f"expected date, got {type(value).__name__}: {value!r}")


# -- timedelta ------------------------------------------------------------------------

def to_whisper_timedelta(value, *, unit: str = "seconds") -> timedelta:
    if isinstance(value, timedelta):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DateTimeBridgeError(
            f"expected timedelta or number of {unit}, got {value!r}")
    return timedelta(**{unit: value}) if unit in (
        "days", "seconds", "microseconds", "milliseconds", "minutes", "hours", "weeks") \
        else (_ for _ in ()).throw(
            DateTimeBridgeError(f"unknown timedelta unit {unit!r}"))


def timedelta_to_seconds(value) -> float:
    if not isinstance(value, timedelta):
        raise DateTimeBridgeError(f"expected timedelta, got {type(value).__name__}")
    return value.total_seconds()


__all__ = [
    "DateTimeBridgeError",
    "to_whisper_decimal", "from_whisper_decimal", "decimal_to_str",
    "decimal_to_int", "decimal_to_float",
    "to_whisper_datetime", "from_whisper_datetime", "to_iso_z",
    "epoch_seconds", "date_to_datetime",
    "to_whisper_timedelta", "timedelta_to_seconds",
]
