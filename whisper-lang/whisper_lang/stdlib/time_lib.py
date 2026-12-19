"""Whisper stdlib: time (WHISP-086) - ``now_utc``, ``monotonic_ms``, ``Duration`` arithmetic and ``sleep``.

Design rules (so results are identical on every platform and under the native compiler):

* **Integer nanoseconds everywhere.**  A ``Duration`` is a signed 64-bit count of nanoseconds (about +-292 years);
  a ``Timestamp`` is signed 64-bit nanoseconds since 1970-01-01T00:00:00Z (years 1677..2262).  No floating point is
  stored, so nothing drifts.  Anything that would leave the i64 range raises ``TimeError("OVERFLOW")`` -- there is no
  silent wrap -- and every ``checked_*`` variant returns ``None`` instead (Whisper's ``Option``).
* **Exact, documented division.**  ``a // b`` truncates toward zero and ``a % b`` takes the sign of ``a`` (C semantics),
  so ``a == (a // b) * b + a % b`` always holds.  Scaling by a float rounds half-to-even on the exact float value.
* **Civil dates are computed here** (Howard Hinnant's days<->civil algorithm), not delegated to ``datetime``, so the
  native build can mirror it; the tests prove it equal to ``datetime`` across 1677..2262, including leap days.
* **The clock is injectable** (``TimeSource``).  ``monotonic_*`` can never go backwards even if the source misbehaves,
  and ``sleep`` guarantees *at least* the requested time on the monotonic clock (it re-sleeps when the OS wakes early) and
  can be cancelled with a ``threading.Event``.

Whisper-facing surface is listed in ``EXPORTS`` for the stdlib registry.
"""
from __future__ import annotations

import math
import re
import sys
import threading
import time as _time
from fractions import Fraction
from typing import Any, Callable, Optional

__all__ = ["TimeError", "Duration", "Timestamp", "TimeSource", "Stopwatch", "Deadline", "now_utc", "now_ns",
           "monotonic_ms", "monotonic_ns", "sleep", "sleep_ms", "measure", "set_time_source", "EXPORTS"]

PASS_TOKEN = "WHISP-086 PASS"
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
_NS = {"ns": 1, "us": 1_000, "µs": 1_000, "ms": 1_000_000, "s": 1_000_000_000, "m": 60 * 1_000_000_000,
       "h": 3600 * 1_000_000_000, "d": 86400 * 1_000_000_000, "w": 7 * 86400 * 1_000_000_000}
_FORMAT_UNITS = (("d", _NS["d"]), ("h", _NS["h"]), ("m", _NS["m"]), ("s", _NS["s"]), ("ms", _NS["ms"]),
                 ("us", _NS["us"]), ("ns", 1))


class TimeError(ValueError):
    """Misuse of a time helper.  ``code`` is stable: BAD_TYPE, BAD_VALUE, BAD_UNIT, BAD_FORMAT, OVERFLOW, NEGATIVE,
    DIVIDE_BY_ZERO."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.detail = code, message


def _int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TimeError("BAD_TYPE", f"{what} must be an int, got {type(value).__name__}")
    return value


def _fit(n: int, what: str = "result") -> int:
    if n < I64_MIN or n > I64_MAX:
        raise TimeError("OVERFLOW", f"{what} {n} does not fit in a signed 64-bit nanosecond count")
    return n


def _round_half_even(fr: Fraction) -> int:
    return round(fr)  # Fraction.__round__ with no digits rounds half to even


# ====================================================================================== Duration
class Duration:
    """A signed length of time in whole nanoseconds."""

    __slots__ = ("_ns",)

    def __init__(self, nanos: int = 0) -> None:
        object.__setattr__(self, "_ns", _fit(_int(nanos, "nanos"), "duration"))

    def __setattr__(self, *_: Any) -> None:
        raise AttributeError("Duration is immutable")

    # -- construction (exact for ints; floats round half-to-even on their exact value)
    @classmethod
    def _from_unit(cls, amount: Any, unit_ns: int, what: str) -> "Duration":
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise TimeError("BAD_TYPE", f"{what} must be an int or float, got {type(amount).__name__}")
        if isinstance(amount, float):
            if not math.isfinite(amount):
                raise TimeError("BAD_VALUE", f"{what} must be finite, got {amount!r}")
            return cls(_fit(_round_half_even(Fraction(amount) * unit_ns), "duration"))
        return cls(_fit(amount * unit_ns, "duration"))

    @classmethod
    def nanos(cls, n: int) -> "Duration":
        return cls(n)

    @classmethod
    def micros(cls, n: Any) -> "Duration":
        return cls._from_unit(n, _NS["us"], "micros")

    @classmethod
    def millis(cls, n: Any) -> "Duration":
        return cls._from_unit(n, _NS["ms"], "millis")

    @classmethod
    def seconds(cls, n: Any) -> "Duration":
        return cls._from_unit(n, _NS["s"], "seconds")

    @classmethod
    def minutes(cls, n: Any) -> "Duration":
        return cls._from_unit(n, _NS["m"], "minutes")

    @classmethod
    def hours(cls, n: Any) -> "Duration":
        return cls._from_unit(n, _NS["h"], "hours")

    @classmethod
    def days(cls, n: Any) -> "Duration":
        return cls._from_unit(n, _NS["d"], "days")

    @classmethod
    def zero(cls) -> "Duration":
        return cls(0)

    # -- accessors
    @property
    def as_nanos(self) -> int:
        return self._ns

    def as_micros(self) -> int:
        return _trunc_div(self._ns, 1_000)

    def as_millis(self) -> int:
        return _trunc_div(self._ns, 1_000_000)

    def as_secs(self) -> int:
        return _trunc_div(self._ns, 1_000_000_000)

    def total_seconds(self) -> float:
        return self._ns / 1e9

    def total_millis(self) -> float:
        return self._ns / 1e6

    def is_zero(self) -> bool:
        return self._ns == 0

    def is_negative(self) -> bool:
        return self._ns < 0

    # -- arithmetic
    def _other(self, other: Any, op: str) -> int:
        if isinstance(other, Duration):
            return other._ns
        raise TimeError("BAD_TYPE", f"cannot {op} a Duration and {type(other).__name__}")

    def __add__(self, other: Any) -> "Duration":
        if isinstance(other, Timestamp):
            return other + self
        return Duration(self._ns + self._other(other, "add"))

    def __radd__(self, other: Any) -> "Duration":
        if isinstance(other, int) and not isinstance(other, bool) and other == 0:
            return self  # lets sum(durations) work
        if isinstance(other, Timestamp):
            return other + self
        raise TimeError("BAD_TYPE", f"cannot add {type(other).__name__} and a Duration")

    def __sub__(self, other: Any) -> "Duration":
        return Duration(self._ns - self._other(other, "subtract"))

    def __neg__(self) -> "Duration":
        return Duration(-self._ns)

    def __pos__(self) -> "Duration":
        return self

    def __abs__(self) -> "Duration":
        return Duration(abs(self._ns))

    def __mul__(self, k: Any) -> "Duration":
        if isinstance(k, bool) or not isinstance(k, (int, float)):
            raise TimeError("BAD_TYPE", f"a Duration can only be multiplied by a number, got {type(k).__name__}")
        if isinstance(k, float):
            if not math.isfinite(k):
                raise TimeError("BAD_VALUE", f"multiplier must be finite, got {k!r}")
            return Duration(_fit(_round_half_even(Fraction(self._ns) * Fraction(k)), "product"))
        return Duration(self._ns * k)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Any:
        """``Duration / Duration`` -> float ratio; ``Duration / number`` -> Duration (rounded half-to-even)."""
        if isinstance(other, Duration):
            if other._ns == 0:
                raise TimeError("DIVIDE_BY_ZERO", "division by a zero Duration")
            return self._ns / other._ns
        if isinstance(other, bool) or not isinstance(other, (int, float)):
            raise TimeError("BAD_TYPE", f"cannot divide a Duration by {type(other).__name__}")
        if other == 0:
            raise TimeError("DIVIDE_BY_ZERO", "division of a Duration by zero")
        if isinstance(other, float) and not math.isfinite(other):
            raise TimeError("BAD_VALUE", f"divisor must be finite, got {other!r}")
        return Duration(_fit(_round_half_even(Fraction(self._ns) / Fraction(other)), "quotient"))

    def __floordiv__(self, other: Any) -> Any:
        """Truncating division: by a Duration -> int count; by an int -> Duration.  Rounds toward zero."""
        if isinstance(other, Duration):
            if other._ns == 0:
                raise TimeError("DIVIDE_BY_ZERO", "division by a zero Duration")
            return _trunc_div(self._ns, other._ns)
        n = _int(other, "divisor")
        if n == 0:
            raise TimeError("DIVIDE_BY_ZERO", "division of a Duration by zero")
        return Duration(_fit(_trunc_div(self._ns, n), "quotient"))

    def __mod__(self, other: Any) -> "Duration":
        """Remainder with the sign of ``self``: ``a == (a // b) * b + a % b``."""
        if not isinstance(other, Duration):
            raise TimeError("BAD_TYPE", f"cannot take a Duration modulo {type(other).__name__}")
        if other._ns == 0:
            raise TimeError("DIVIDE_BY_ZERO", "modulo by a zero Duration")
        return Duration(self._ns - _trunc_div(self._ns, other._ns) * other._ns)

    # -- checked variants return None instead of raising OVERFLOW
    def checked_add(self, other: "Duration") -> Optional["Duration"]:
        n = self._ns + self._other(other, "add")
        return Duration(n) if I64_MIN <= n <= I64_MAX else None

    def checked_sub(self, other: "Duration") -> Optional["Duration"]:
        n = self._ns - self._other(other, "subtract")
        return Duration(n) if I64_MIN <= n <= I64_MAX else None

    def checked_mul(self, k: int) -> Optional["Duration"]:
        n = self._ns * _int(k, "multiplier")
        return Duration(n) if I64_MIN <= n <= I64_MAX else None

    def saturating_add(self, other: "Duration") -> "Duration":
        return Duration(max(I64_MIN, min(I64_MAX, self._ns + self._other(other, "add"))))

    # -- comparison / hashing
    def _cmp(self, other: Any) -> int:
        if not isinstance(other, Duration):
            raise TimeError("BAD_TYPE", f"cannot compare a Duration with {type(other).__name__}")
        return other._ns

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Duration) and self._ns == other._ns

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    def __lt__(self, other: Any) -> bool:
        return self._ns < self._cmp(other)

    def __le__(self, other: Any) -> bool:
        return self._ns <= self._cmp(other)

    def __gt__(self, other: Any) -> bool:
        return self._ns > self._cmp(other)

    def __ge__(self, other: Any) -> bool:
        return self._ns >= self._cmp(other)

    def __hash__(self) -> int:
        return hash(("Duration", self._ns))

    def __bool__(self) -> bool:
        return self._ns != 0

    # -- text
    def format(self) -> str:
        """Canonical text such as ``1h30m15s500ms``; ``parse(format(d)) == d`` for every duration."""
        if self._ns == 0:
            return "0s"
        rest, parts = abs(self._ns), []
        for name, unit in _FORMAT_UNITS:
            q, rest = divmod(rest, unit)
            if q:
                parts.append(f"{q}{name}")
        return ("-" if self._ns < 0 else "") + "".join(parts)

    __str__ = format

    def __repr__(self) -> str:
        return f"Duration({self.format()})"

    @classmethod
    def parse(cls, text: str) -> "Duration":
        """``"1h30m"``, ``"-2m30.5s"``, ``"250ms"``, ``"1d2h3m4s5ms6us7ns"``, ``"1w"``.  Units: ns us µs ms s m h d w."""
        if not isinstance(text, str):
            raise TimeError("BAD_TYPE", f"duration text must be a str, got {type(text).__name__}")
        s = text.strip()
        sign = 1
        if s[:1] in "+-" and s:
            sign, s = (-1 if s[0] == "-" else 1), s[1:]
        if not s:
            raise TimeError("BAD_FORMAT", f"empty duration: {text!r}")
        if s == "0":
            return cls(0)
        pos, total, seen = 0, Fraction(0), []
        for m in _TOKEN.finditer(s):
            if m.start() != pos:
                break
            pos = m.end()
            amount, unit = m.group(1), m.group(2)
            if unit not in _NS:
                raise TimeError("BAD_UNIT", f"unknown unit {unit!r} in {text!r}")
            if unit in seen:
                raise TimeError("BAD_FORMAT", f"unit {unit!r} appears twice in {text!r}")
            seen.append(unit)
            total += Fraction(amount) * _NS[unit]
        if pos != len(s) or not seen:
            raise TimeError("BAD_FORMAT", f"cannot parse duration {text!r}")
        if total.denominator != 1:
            total = Fraction(_round_half_even(total))
        return cls(_fit(sign * int(total), "duration"))


_TOKEN = re.compile(r"([0-9]+(?:\.[0-9]+)?)([A-Za-zµ]+)")   # ASCII digits only: \d would also match e.g. Arabic-Indic


def _trunc_div(a: int, b: int) -> int:
    """Integer division rounding toward zero (Python's ``//`` floors)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


# ====================================================================================== Timestamp
def _days_from_civil(y: int, m: int, d: int) -> int:
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _civil_from_days(z: int) -> tuple:
    z += 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    return y + (m <= 2), m, d


def is_leap_year(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def days_in_month(y: int, m: int) -> int:
    return 29 if m == 2 and is_leap_year(y) else (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[m - 1]


_RFC3339 = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})[Tt]([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,9}))?"
                      r"([Zz]|[+-][0-9]{2}:[0-9]{2})")


class Timestamp:
    """A point on the UTC timeline, in nanoseconds since the Unix epoch."""

    __slots__ = ("_ns",)

    def __init__(self, unix_ns: int) -> None:
        object.__setattr__(self, "_ns", _fit(_int(unix_ns, "unix_ns"), "timestamp"))

    def __setattr__(self, *_: Any) -> None:
        raise AttributeError("Timestamp is immutable")

    @classmethod
    def from_unix_ns(cls, ns: int) -> "Timestamp":
        return cls(ns)

    @classmethod
    def from_unix_seconds(cls, seconds: Any) -> "Timestamp":
        return cls(Duration.seconds(seconds).as_nanos)

    @classmethod
    def from_parts(cls, year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0,
                   nanosecond: int = 0) -> "Timestamp":
        for name, v in (("year", year), ("month", month), ("day", day), ("hour", hour), ("minute", minute),
                        ("second", second), ("nanosecond", nanosecond)):
            _int(v, name)
        if not 1 <= month <= 12:
            raise TimeError("BAD_VALUE", f"month {month} is not in 1..12")
        if not 1 <= day <= days_in_month(year, month):
            raise TimeError("BAD_VALUE", f"day {day} is not valid for {year:04d}-{month:02d}")
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59 and 0 <= nanosecond <= 999_999_999):
            raise TimeError("BAD_VALUE", f"time {hour:02d}:{minute:02d}:{second:02d}.{nanosecond:09d} is out of range")
        days = _days_from_civil(year, month, day)
        return cls(_fit(((days * 86400 + hour * 3600 + minute * 60 + second) * 1_000_000_000) + nanosecond, "timestamp"))

    @classmethod
    def parse(cls, text: str) -> "Timestamp":
        """Strict RFC 3339: ``2026-12-12T13:10:13.5Z`` or with a ``+hh:mm`` / ``-hh:mm`` offset (converted to UTC)."""
        if not isinstance(text, str):
            raise TimeError("BAD_TYPE", f"timestamp text must be a str, got {type(text).__name__}")
        m = _RFC3339.fullmatch(text)
        if not m:
            raise TimeError("BAD_FORMAT", f"not an RFC 3339 timestamp: {text!r}")
        y, mo, d, h, mi, s = (int(m.group(i)) for i in range(1, 7))
        frac = int((m.group(7) or "0").ljust(9, "0"))
        zone = m.group(8)
        offset = 0
        if zone not in ("Z", "z"):
            oh, om = int(zone[1:3]), int(zone[4:6])
            if oh > 23 or om > 59:
                raise TimeError("BAD_VALUE", f"UTC offset {zone} is out of range")
            offset = (oh * 3600 + om * 60) * (1 if zone[0] == "+" else -1)
        base = cls.from_parts(y, mo, d, h, mi, s, frac)
        return cls(_fit(base._ns - offset * 1_000_000_000, "timestamp"))

    # -- accessors
    @property
    def unix_ns(self) -> int:
        return self._ns

    def unix_seconds(self) -> int:
        return self._ns // 1_000_000_000          # floor: the second containing this instant

    def unix_millis(self) -> int:
        return self._ns // 1_000_000

    def parts(self) -> tuple:
        """``(year, month, day, hour, minute, second, nanosecond)`` in UTC."""
        secs, nanos = divmod(self._ns, 1_000_000_000)
        days, rem = divmod(secs, 86400)
        y, mo, d = _civil_from_days(days)
        return y, mo, d, rem // 3600, rem % 3600 // 60, rem % 60, nanos

    def weekday(self) -> int:
        """0 = Monday .. 6 = Sunday."""
        return (self._ns // 1_000_000_000 // 86400 + 3) % 7

    def iso(self) -> str:
        y, mo, d, h, mi, s, ns = self.parts()
        frac = f".{ns:09d}".rstrip("0") if ns else ""
        return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}{frac}Z"

    __str__ = iso

    def __repr__(self) -> str:
        return f"Timestamp({self.iso()})"

    # -- arithmetic / comparison
    def __add__(self, other: Any) -> "Timestamp":
        if not isinstance(other, Duration):
            raise TimeError("BAD_TYPE", f"a Timestamp can only be shifted by a Duration, got {type(other).__name__}")
        return Timestamp(self._ns + other._ns)

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        if isinstance(other, Timestamp):
            return Duration(self._ns - other._ns)
        if isinstance(other, Duration):
            return Timestamp(self._ns - other._ns)
        raise TimeError("BAD_TYPE", f"cannot subtract {type(other).__name__} from a Timestamp")

    def _cmp(self, other: Any) -> int:
        if not isinstance(other, Timestamp):
            raise TimeError("BAD_TYPE", f"cannot compare a Timestamp with {type(other).__name__}")
        return other._ns

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Timestamp) and self._ns == other._ns

    def __ne__(self, other: Any) -> bool:
        return not self.__eq__(other)

    def __lt__(self, other: Any) -> bool:
        return self._ns < self._cmp(other)

    def __le__(self, other: Any) -> bool:
        return self._ns <= self._cmp(other)

    def __gt__(self, other: Any) -> bool:
        return self._ns > self._cmp(other)

    def __ge__(self, other: Any) -> bool:
        return self._ns >= self._cmp(other)

    def __hash__(self) -> int:
        return hash(("Timestamp", self._ns))


# ====================================================================================== clock + sleep
class TimeSource:
    """Where time comes from.  Subclass (or pass callables) to make time deterministic in tests."""

    def __init__(self, wall_ns: Callable[[], int] = _time.time_ns, mono_ns: Callable[[], int] = _time.monotonic_ns,
                 sleeper: Callable[[float], None] = _time.sleep) -> None:
        self._wall, self._mono, self._sleeper = wall_ns, mono_ns, sleeper
        self._lock = threading.Lock()
        self._last_mono = I64_MIN

    def wall_ns(self) -> int:
        return _int(self._wall(), "wall clock reading")

    def monotonic_ns(self) -> int:
        """Never decreases, even if the underlying clock steps backwards."""
        reading = _int(self._mono(), "monotonic clock reading")
        with self._lock:
            if reading > self._last_mono:
                self._last_mono = reading
            return self._last_mono

    def sleep_seconds(self, seconds: float) -> None:
        self._sleeper(seconds)


_source = TimeSource()
_source_lock = threading.Lock()


def set_time_source(source: Optional[TimeSource]) -> TimeSource:
    """Install a replacement clock (``None`` restores the real one); returns the previous source."""
    global _source
    with _source_lock:
        prev, _source = _source, (source if source is not None else TimeSource())
    return prev


def now_ns() -> int:
    return _source.wall_ns()


def now_utc() -> Timestamp:
    return Timestamp(_source.wall_ns())


def monotonic_ns() -> int:
    return _source.monotonic_ns()


def monotonic_ms() -> int:
    """Milliseconds on a clock that never goes backwards; only differences are meaningful."""
    return _source.monotonic_ns() // 1_000_000


def sleep(duration: Duration, cancel: Optional[threading.Event] = None) -> bool:
    """Block for AT LEAST ``duration`` (measured on the monotonic clock).

    Returns ``True`` when the full time elapsed, ``False`` if ``cancel`` was set first.  Zero returns at once;
    a negative duration raises ``TimeError("NEGATIVE")``.
    """
    if not isinstance(duration, Duration):
        raise TimeError("BAD_TYPE", f"sleep needs a Duration, got {type(duration).__name__}")
    if duration._ns < 0:
        raise TimeError("NEGATIVE", f"cannot sleep for a negative duration ({duration.format()})")
    src = _source
    if cancel is not None and cancel.is_set():
        return False
    deadline = src.monotonic_ns() + duration._ns
    while True:
        remaining = deadline - src.monotonic_ns()
        if remaining <= 0:
            return True
        if cancel is not None:
            if cancel.wait(min(remaining / 1e9, 3600.0)):
                return False
        else:
            src.sleep_seconds(min(remaining / 1e9, 3600.0))


def sleep_ms(ms: int, cancel: Optional[threading.Event] = None) -> bool:
    return sleep(Duration.millis(_int(ms, "ms")), cancel)


class Stopwatch:
    """Measures elapsed monotonic time."""

    def __init__(self, source: Optional[TimeSource] = None) -> None:
        self._src = source or _source
        self._start = self._src.monotonic_ns()
        self._lap = self._start

    def elapsed(self) -> Duration:
        return Duration(self._src.monotonic_ns() - self._start)

    def lap(self) -> Duration:
        now = self._src.monotonic_ns()
        d, self._lap = Duration(now - self._lap), now
        return d

    def restart(self) -> Duration:
        d = self.elapsed()
        self._start = self._lap = self._src.monotonic_ns()
        return d


class Deadline:
    """A point on the monotonic clock: ``Deadline.after(Duration.seconds(5))``."""

    def __init__(self, at_ns: int, source: Optional[TimeSource] = None) -> None:
        self._src, self._at = source or _source, _int(at_ns, "at_ns")

    @classmethod
    def after(cls, duration: Duration, source: Optional[TimeSource] = None) -> "Deadline":
        if not isinstance(duration, Duration):
            raise TimeError("BAD_TYPE", f"Deadline.after needs a Duration, got {type(duration).__name__}")
        src = source or _source
        return cls(src.monotonic_ns() + duration._ns, src)

    def remaining(self) -> Duration:
        return Duration(max(0, self._at - self._src.monotonic_ns()))

    def expired(self) -> bool:
        return self._src.monotonic_ns() >= self._at


def measure(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple:
    """Run ``fn`` and return ``(result, Duration)`` measured on the monotonic clock."""
    sw = Stopwatch()
    result = fn(*args, **kwargs)
    return result, sw.elapsed()


EXPORTS = {
    "Duration": Duration, "Timestamp": Timestamp, "Stopwatch": Stopwatch, "Deadline": Deadline,
    "now_utc": now_utc, "monotonic_ms": monotonic_ms, "monotonic_ns": monotonic_ns, "sleep": sleep,
    "sleep_ms": sleep_ms, "measure": measure,
}


def main(argv: Optional[list] = None) -> int:
    d = Duration.hours(1) + Duration.minutes(30) + Duration.seconds(15.5)
    print(f"duration {d.format()} = {d.as_millis()} ms; * 2 = {(d * 2).format()}; // 7m = {d // Duration.minutes(7)}; % 7m = {(d % Duration.minutes(7)).format()}")
    assert d.format() == "1h30m15s500ms" and Duration.parse(d.format()) == d
    ts = Timestamp.parse("2000-02-29T23:59:59.999999999Z")
    nxt = ts + Duration.nanos(1)
    print(f"{ts.iso()} + 1ns = {nxt.iso()} (weekday {nxt.weekday()})")
    assert nxt.iso() == "2000-03-01T00:00:00Z" and Timestamp.parse("2026-12-12T08:10:13-05:00").iso() == "2026-12-12T13:10:13Z"
    a = monotonic_ms()
    sw = Stopwatch()
    assert sleep(Duration.millis(40)) is True
    b = monotonic_ms()
    print(f"slept: monotonic advanced {b - a} ms (stopwatch {sw.elapsed().as_millis()} ms), wall now {now_utc().iso()}")
    assert b - a >= 40 and sw.elapsed() >= Duration.millis(40)
    ev = threading.Event()
    threading.Timer(0.05, ev.set).start()
    t0 = monotonic_ms()
    assert sleep(Duration.seconds(30), cancel=ev) is False and monotonic_ms() - t0 < 5000
    print(f"{PASS_TOKEN}: integer-nanosecond Duration/Timestamp, monotonic clock, guaranteed-minimum cancellable sleep")
    return 0


if __name__ == "__main__":
    sys.exit(main())
