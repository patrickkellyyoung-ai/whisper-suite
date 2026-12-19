"""WHISP-086: Whisper stdlib time library.

Acceptance: ``pytest tests/test_whisp_086_time.py`` validates duration math and monotonic ordering.

Oracles used (none share code with the module): exact ``fractions.Fraction`` arithmetic for every Duration operation,
Python's ``datetime`` for the civil-calendar algorithm across 1677..2262, ``time.perf_counter`` for real sleeps.

Run:  python tests/test_whisp_086_time.py     (or pytest)
"""
from __future__ import annotations

import datetime as dt
import random
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib import time_lib as tl  # noqa: E402
from whisper_lang.stdlib.time_lib import Deadline, Duration, Stopwatch, TimeError, TimeSource, Timestamp  # noqa: E402

I64_MAX, I64_MIN = tl.I64_MAX, tl.I64_MIN
EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)


def code(excinfo) -> str:
    return excinfo.value.code


@pytest.fixture(autouse=True)
def restore_clock():
    prev = tl.set_time_source(None)
    yield
    tl.set_time_source(None)


class FakeSource(TimeSource):
    """Fully controlled clock; ``sleep_seconds`` advances it (optionally waking early)."""

    def __init__(self, start=1_000_000_000, wake_fraction=1.0):
        self.mono, self.wall, self.slept, self.wake_fraction = start, 1_700_000_000_000_000_000, [], wake_fraction
        self._lock = threading.Lock()
        self._last_mono = I64_MIN

    def wall_ns(self):
        return self.wall

    def monotonic_ns(self):
        with self._lock:
            if self.mono > self._last_mono:
                self._last_mono = self.mono
            return self._last_mono

    def sleep_seconds(self, seconds):
        self.slept.append(seconds)
        self.mono += max(1, int(seconds * 1e9 * self.wake_fraction))


# ================================================================================ Duration: construction
def test_unit_constructors_are_exact():
    assert Duration.nanos(7).as_nanos == 7
    assert Duration.micros(3).as_nanos == 3_000
    assert Duration.millis(2).as_nanos == 2_000_000
    assert Duration.seconds(1).as_nanos == 10 ** 9
    assert Duration.minutes(1).as_nanos == 60 * 10 ** 9
    assert Duration.hours(1).as_nanos == 3600 * 10 ** 9
    assert Duration.days(1).as_nanos == 86400 * 10 ** 9
    assert Duration.zero().as_nanos == 0 and Duration().as_nanos == 0
    assert Duration.seconds(-2).as_nanos == -2 * 10 ** 9


def test_float_constructors_round_half_even_on_the_exact_value():
    assert Duration.seconds(1.5).as_nanos == 1_500_000_000
    assert Duration.millis(0.5).as_nanos == 500_000
    assert Duration.nanos(5).as_nanos == 5
    assert Duration.micros(0.0005).as_nanos == round(Fraction(0.0005) * 1000)
    # exactly half a nanosecond: 0.0000005 ms is not exactly representable, so use values that are
    assert Duration.micros(0.0005 * 0 + 0.5).as_nanos == 500
    for f in (0.1, 0.7, 1 / 3, 2.5e-7, 123456.789):
        assert Duration.seconds(f).as_nanos == round(Fraction(f) * 10 ** 9)


@pytest.mark.parametrize("bad", ["1", None, [1], True, b"1", 1 + 2j])
def test_constructors_reject_non_numbers(bad):
    with pytest.raises(TimeError) as e:
        Duration.seconds(bad)
    assert code(e) == "BAD_TYPE"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_constructors_reject_non_finite(bad):
    with pytest.raises(TimeError) as e:
        Duration.seconds(bad)
    assert code(e) == "BAD_VALUE"


def test_nanos_must_be_int_and_within_i64():
    for bad in (1.5, "1", True, None):
        with pytest.raises(TimeError) as e:
            Duration(bad)
        assert code(e) == "BAD_TYPE"
    Duration(I64_MAX)
    Duration(I64_MIN)
    for n in (I64_MAX + 1, I64_MIN - 1, 10 ** 30):
        with pytest.raises(TimeError) as e:
            Duration(n)
        assert code(e) == "OVERFLOW"
    with pytest.raises(TimeError):
        Duration.days(10 ** 6)          # ~2740 years


def test_duration_is_immutable_hashable_and_usable_as_a_key():
    d = Duration.seconds(5)
    with pytest.raises(AttributeError):
        d._ns = 1
    with pytest.raises(AttributeError):
        d.x = 1
    assert {Duration.millis(5000): "a"}[d] == "a" and len({d, Duration.seconds(5), Duration.seconds(6)}) == 2


# ================================================================================ Duration: arithmetic vs exact oracle
def rand_ns(rng, bound=10 ** 15):
    return rng.randint(-bound, bound)


def test_add_sub_neg_abs_match_integer_arithmetic():
    rng = random.Random(1)
    for _ in range(2000):
        a, b = rand_ns(rng), rand_ns(rng)
        da, db = Duration(a), Duration(b)
        assert (da + db).as_nanos == a + b and (da - db).as_nanos == a - b
        assert (-da).as_nanos == -a and abs(da).as_nanos == abs(a) and (+da) == da
        assert (da + db) - db == da


def test_multiplication_by_int_and_float():
    rng = random.Random(2)
    for _ in range(1500):
        a, k = rand_ns(rng, 10 ** 12), rng.randint(-1000, 1000)
        assert (Duration(a) * k).as_nanos == a * k and (k * Duration(a)).as_nanos == a * k
        f = rng.uniform(-50, 50)
        assert (Duration(a) * f).as_nanos == round(Fraction(a) * Fraction(f)), (a, f)
    assert (Duration.nanos(5) * 0.5).as_nanos == 2     # 2.5 -> 2 (half to even)
    assert (Duration.nanos(7) * 0.5).as_nanos == 4     # 3.5 -> 4


def test_true_division_by_duration_and_by_number():
    assert Duration.seconds(3) / Duration.seconds(2) == 1.5
    assert Duration.seconds(-3) / Duration.seconds(2) == -1.5
    assert (Duration.seconds(9) / 3) == Duration.seconds(3)
    assert (Duration.nanos(5) / 2).as_nanos == 2 and (Duration.nanos(7) / 2).as_nanos == 4   # half to even
    assert (Duration.seconds(1) / 0.5).as_nanos == 2 * 10 ** 9
    rng = random.Random(3)
    for _ in range(1000):
        a, k = rand_ns(rng, 10 ** 12), rng.choice([-7, -3, -1, 1, 2, 3, 7, 10, 123456789])
        assert (Duration(a) / k).as_nanos == round(Fraction(a, k))


def test_floor_division_truncates_toward_zero_and_modulo_follows_the_dividend():
    rng = random.Random(4)
    for _ in range(3000):
        a = rand_ns(rng, 10 ** 13)
        b = rng.choice([x for x in (rand_ns(rng, 10 ** 9), rng.randint(1, 50), -rng.randint(1, 50)) if x])
        da, db = Duration(a), Duration(b)
        q, r = da // db, da % db
        assert q == int(Fraction(a, b))                         # truncation toward zero
        assert r.as_nanos == a - q * b
        assert a == q * b + r.as_nanos                          # the defining identity
        assert r.as_nanos == 0 or (r.as_nanos > 0) == (a > 0)   # sign of the dividend
        assert abs(r.as_nanos) < abs(b)
    assert Duration.seconds(-7) // Duration.seconds(2) == -3 and (Duration.seconds(-7) % Duration.seconds(2)) == Duration.seconds(-1)
    assert (Duration.seconds(10) // 4).as_nanos == 2_500_000_000 and (Duration.nanos(-7) // 2).as_nanos == -3


def test_division_by_zero_and_wrong_types():
    z = Duration.zero()
    for op in (lambda: Duration.seconds(1) / z, lambda: Duration.seconds(1) // z, lambda: Duration.seconds(1) % z,
               lambda: Duration.seconds(1) / 0, lambda: Duration.seconds(1) // 0, lambda: Duration.seconds(1) / 0.0):
        with pytest.raises(TimeError) as e:
            op()
        assert code(e) == "DIVIDE_BY_ZERO"
    for op in (lambda: Duration.seconds(1) + 1, lambda: Duration.seconds(1) - "x", lambda: Duration.seconds(1) * "2",
               lambda: Duration.seconds(1) * True, lambda: Duration.seconds(1) / "2", lambda: Duration.seconds(1) % 2,
               lambda: Duration.seconds(1) < 3, lambda: 1 + Duration.seconds(1)):
        with pytest.raises(TimeError) as e:
            op()
        assert code(e) == "BAD_TYPE"
    with pytest.raises(TimeError):
        Duration.seconds(1) * float("nan")
    with pytest.raises(TimeError):
        Duration.seconds(1) / float("inf")


def test_overflow_raises_never_wraps_and_checked_variants_return_none():
    big = Duration(I64_MAX)
    for op in (lambda: big + Duration.nanos(1), lambda: Duration(I64_MIN) - Duration.nanos(1), lambda: big * 2,
               lambda: -Duration(I64_MIN), lambda: abs(Duration(I64_MIN)), lambda: Duration.seconds(10 ** 10) * 100):
        with pytest.raises(TimeError) as e:
            op()
        assert code(e) == "OVERFLOW"
    assert big.checked_add(Duration.nanos(1)) is None
    assert big.checked_add(Duration.nanos(-1)).as_nanos == I64_MAX - 1
    assert Duration(I64_MIN).checked_sub(Duration.nanos(1)) is None and big.checked_mul(2) is None
    assert Duration.seconds(3).checked_mul(4) == Duration.seconds(12)
    assert big.saturating_add(Duration.seconds(5)) == big
    assert Duration(I64_MIN).saturating_add(Duration.seconds(-5)) == Duration(I64_MIN)


def test_sum_works_via_radd_zero():
    assert sum([Duration.seconds(1), Duration.millis(500), Duration.minutes(1)]) == Duration.parse("1m1s500ms")


def test_comparisons_total_order_and_accessors():
    ds = [Duration.seconds(-1), Duration.zero(), Duration.nanos(1), Duration.millis(1), Duration.seconds(1)]
    assert sorted(reversed(ds)) == ds
    assert Duration.seconds(1) == Duration.millis(1000) and Duration.seconds(1) != Duration.millis(999)
    assert Duration.seconds(1) <= Duration.seconds(1) and Duration.seconds(2) > Duration.seconds(1) >= Duration.seconds(1)
    assert Duration.seconds(1) != 1_000_000_000 and Duration.seconds(1) != "1s" and not Duration.seconds(1) == None  # noqa: E711
    assert not Duration.zero() and Duration.nanos(1) and Duration.zero().is_zero() and Duration.seconds(-1).is_negative()
    d = Duration.nanos(2_999_999_999)
    assert (d.as_micros(), d.as_millis(), d.as_secs()) == (2_999_999, 2_999, 2)
    n = Duration.nanos(-2_999_999_999)
    assert (n.as_micros(), n.as_millis(), n.as_secs()) == (-2_999_999, -2_999, -2)       # truncates toward zero
    assert Duration.millis(1500).total_seconds() == 1.5 and Duration.micros(2500).total_millis() == 2.5


# ================================================================================ Duration: text
GOLDEN = [
    ("0s", 0), ("1ns", 1), ("1us", 1000), ("1ms", 10 ** 6), ("1s", 10 ** 9), ("1m", 60 * 10 ** 9), ("1h", 3600 * 10 ** 9),
    ("1d", 86400 * 10 ** 9), ("1h30m", 5400 * 10 ** 9), ("1h30m15s500ms", 5415500 * 10 ** 6), ("-2m30s", -150 * 10 ** 9),
    ("1s1ns", 10 ** 9 + 1), ("1d1ns", 86400 * 10 ** 9 + 1), ("5s250ms", 5_250_000_000),
]


@pytest.mark.parametrize("text,ns", GOLDEN)
def test_canonical_format_and_parse_golden(text, ns):
    assert Duration(ns).format() == text and str(Duration(ns)) == text
    assert Duration.parse(text).as_nanos == ns
    assert repr(Duration(ns)) == f"Duration({text})"


@pytest.mark.parametrize("text,ns", [
    ("1.5s", 1_500_000_000), ("0.5ms", 500_000), ("250µs", 250_000), ("250us", 250_000), ("7ns", 7), ("1w", 7 * 86400 * 10 ** 9),
    ("1d2h3m4s5ms6us7ns", ((((1 * 24 + 2) * 60 + 3) * 60 + 4) * 1000 + 5) * 10 ** 6 + 6000 + 7), ("+3s", 3 * 10 ** 9),
    ("  2m  ", 120 * 10 ** 9), ("-0.25s", -250_000_000), ("1.2345678915s", 1_234_567_892), ("0", 0), ("-0", 0),
    ("0.4ns", 0), ("0.5ns", 0), ("0.6ns", 1), ("1.5ns", 2), ("2.5ns", 2),
])
def test_parse_accepts_documented_forms(text, ns):
    assert Duration.parse(text).as_nanos == ns


@pytest.mark.parametrize("text", ["", " ", "-", "+", "1", "s", "h30", "1x", "1 s", "1h 30m", "1.2.3s", "--1s", "1s-2s", "1h1h",
                                  "1.s", ".5s", "1e3s", "NaNs", "1s ms", "1,5s", "١s", "9999999999999999999d", "100000000d"])
def test_parse_rejects_malformed_text(text):
    with pytest.raises(TimeError) as e:
        Duration.parse(text)
    assert code(e) in ("BAD_FORMAT", "BAD_UNIT", "OVERFLOW")


def test_parse_error_codes_are_specific():
    for text, want in (("1x", "BAD_UNIT"), ("1h1h", "BAD_FORMAT"), ("", "BAD_FORMAT"), ("999999999999d", "OVERFLOW")):
        with pytest.raises(TimeError) as e:
            Duration.parse(text)
        assert code(e) == want, text
    with pytest.raises(TimeError) as e:
        Duration.parse(5)
    assert code(e) == "BAD_TYPE"


def test_format_parse_round_trip_fuzz():
    rng = random.Random(5)
    cases = [0, 1, -1, I64_MAX, I64_MIN + 1, I64_MIN, 999_999_999, 10 ** 9, 86400 * 10 ** 9 - 1]
    cases += [rng.randint(I64_MIN, I64_MAX) for _ in range(2000)]
    cases += [rng.randint(-10 ** 12, 10 ** 12) for _ in range(2000)]
    for n in cases:
        d = Duration(n)
        assert Duration.parse(d.format()) == d, n


# ================================================================================ Timestamp
def dt_to_ns(d: dt.datetime) -> int:
    delta = d - EPOCH
    return (delta.days * 86400 + delta.seconds) * 10 ** 9 + delta.microseconds * 1000


def test_civil_algorithm_matches_datetime_on_every_day_of_the_range():
    # one probe per day from 1678-01-01 to 2261-12-31, plus the leap-day neighbours
    day = dt.date(1678, 1, 1)
    end = dt.date(2261, 12, 31)
    while day <= end:
        d = dt.datetime(day.year, day.month, day.day, 13, 14, 15, 678901, tzinfo=dt.timezone.utc)
        ns = dt_to_ns(d)
        ts = Timestamp(ns)
        assert ts.parts()[:6] == (d.year, d.month, d.day, 13, 14, 15) and ts.parts()[6] == 678901000, day
        assert ts.weekday() == d.weekday(), day
        assert Timestamp.from_parts(d.year, d.month, d.day, 13, 14, 15, 678901000) == ts
        day += dt.timedelta(days=1)


def test_random_instants_round_trip_through_iso_and_match_datetime():
    rng = random.Random(6)
    for _ in range(3000):
        ns = rng.randint(I64_MIN, I64_MAX)
        ts = Timestamp(ns)
        assert Timestamp.parse(ts.iso()) == ts
        secs = ns // 10 ** 9
        try:
            d = EPOCH + dt.timedelta(seconds=secs)
        except OverflowError:
            continue
        assert ts.parts()[:6] == (d.year, d.month, d.day, d.hour, d.minute, d.second)


@pytest.mark.parametrize("iso,ns", [
    ("1970-01-01T00:00:00Z", 0),
    ("1970-01-01T00:00:00.000000001Z", 1),
    ("1969-12-31T23:59:59.5Z", -500_000_000),
    ("2000-02-29T12:34:56.789Z", 951827696789000000),
    ("2038-01-19T03:14:07Z", 2147483647 * 10 ** 9),
    ("2100-02-28T23:59:59Z", 4107542399 * 10 ** 9),
    ("2100-03-01T00:00:00Z", 4107542400 * 10 ** 9),        # 2100 is NOT a leap year
    ("2262-04-11T23:47:16.854775807Z", I64_MAX),
    ("1677-09-21T00:12:43.145224192Z", I64_MIN),
])
def test_known_instants(iso, ns):
    assert Timestamp.parse(iso).unix_ns == ns
    assert Timestamp(ns).iso() == iso


def test_iso_formatting_trims_fraction_but_keeps_precision():
    assert Timestamp(0).iso() == "1970-01-01T00:00:00Z"
    assert Timestamp(500_000_000).iso() == "1970-01-01T00:00:00.5Z"
    assert Timestamp(123_456_789).iso() == "1970-01-01T00:00:00.123456789Z"
    assert str(Timestamp(10 ** 9)) == "1970-01-01T00:00:01Z" and repr(Timestamp(0)) == "Timestamp(1970-01-01T00:00:00Z)"


@pytest.mark.parametrize("text,iso", [
    ("2026-12-12T08:10:13-05:00", "2026-12-12T13:10:13Z"),
    ("2026-12-12T13:10:13+05:30", "2026-12-12T07:40:13Z"),
    ("2026-12-12T00:30:00+01:00", "2026-12-11T23:30:00Z"),
    ("2026-12-31T23:30:00-01:00", "2027-01-01T00:30:00Z"),
    ("2026-12-12t13:10:13z", "2026-12-12T13:10:13Z"),
    ("2026-12-12T13:10:13.1Z", "2026-12-12T13:10:13.1Z"),
    ("2026-12-12T13:10:13.123456789Z", "2026-12-12T13:10:13.123456789Z"),
])
def test_rfc3339_offsets_are_normalised_to_utc(text, iso):
    assert Timestamp.parse(text).iso() == iso


@pytest.mark.parametrize("text", [
    "", "2026-12-12", "2026-12-12 13:10:13Z", "2026-12-12T13:10:13", "2026-13-01T00:00:00Z", "2026-00-10T00:00:00Z",
    "2026-04-31T00:00:00Z", "2026-02-29T00:00:00Z", "2100-02-29T00:00:00Z", "2026-12-12T24:00:00Z", "2026-12-12T23:60:00Z",
    "2026-12-12T23:59:60Z", "2026-12-12T13:10:13.Z", "2026-12-12T13:10:13.1234567891Z", "2026-12-12T13:10:13+24:00",
    "2026-12-12T13:10:13+05:60", "2026-12-12T13:10:13+0530", "26-12-12T13:10:13Z", "2026-12-12T13:10:13Z ", " 2026-12-12T13:10:13Z",
    "3000-01-01T00:00:00Z", "1000-01-01T00:00:00Z",
    "٢٠٢٦-١٢-١٢T١٣:١٠:١٣Z", "2026-12-12T13:10:13.١Z",        # non-ASCII digits must not be accepted
])
def test_invalid_timestamps_are_rejected(text):
    with pytest.raises(TimeError) as e:
        Timestamp.parse(text)
    assert code(e) in ("BAD_FORMAT", "BAD_VALUE", "OVERFLOW")


def test_leap_day_rules():
    assert Timestamp.parse("2000-02-29T00:00:00Z").parts()[:3] == (2000, 2, 29)
    assert Timestamp.parse("2024-02-29T00:00:00Z").parts()[:3] == (2024, 2, 29)
    for bad in ("1900-02-29T00:00:00Z", "2100-02-29T00:00:00Z", "2023-02-29T00:00:00Z"):
        with pytest.raises(TimeError):
            Timestamp.parse(bad)
    assert [tl.is_leap_year(y) for y in (1900, 2000, 2024, 2100, 2023)] == [False, True, True, False, False]
    assert tl.days_in_month(2024, 2) == 29 and tl.days_in_month(2023, 2) == 28 and tl.days_in_month(2026, 12) == 31


def test_from_parts_validation():
    for args in ((2026, 0, 1), (2026, 13, 1), (2026, 4, 31), (2026, 1, 0), (2026, 1, 1, 24), (2026, 1, 1, 0, 60),
                 (2026, 1, 1, 0, 0, 60), (2026, 1, 1, 0, 0, 0, 10 ** 9), (2026, 1, 1, -1)):
        with pytest.raises(TimeError) as e:
            Timestamp.from_parts(*args)
        assert code(e) == "BAD_VALUE", args
    with pytest.raises(TimeError) as e:
        Timestamp.from_parts(2026, "1", 1)
    assert code(e) == "BAD_TYPE"
    with pytest.raises(TimeError) as e:
        Timestamp.from_parts(5000, 1, 1)
    assert code(e) == "OVERFLOW"


def test_timestamp_arithmetic_and_ordering():
    t = Timestamp.parse("2026-12-12T13:10:13Z")
    later = t + Duration.hours(36)
    assert later.iso() == "2026-12-14T01:10:13Z" and (Duration.hours(36) + t) == later
    assert later - t == Duration.hours(36) and t - later == Duration.hours(-36)
    assert later - Duration.hours(36) == t and t < later and later >= t and t != later and t == Timestamp(t.unix_ns)
    assert sorted([later, t]) == [t, later] and {t: 1}[Timestamp(t.unix_ns)] == 1
    for bad in (lambda: t + 5, lambda: t - "x", lambda: t < 5, lambda: t + t):
        with pytest.raises(TimeError) as e:
            bad()
        assert code(e) == "BAD_TYPE"
    with pytest.raises(TimeError) as e:
        Timestamp(I64_MAX) + Duration.nanos(1)
    assert code(e) == "OVERFLOW"
    with pytest.raises(AttributeError):
        t._ns = 1


def test_unix_accessors_floor_for_negative_instants():
    t = Timestamp(-1)
    assert t.unix_seconds() == -1 and t.unix_millis() == -1 and t.iso() == "1969-12-31T23:59:59.999999999Z"
    assert Timestamp.from_unix_seconds(1.5).unix_ns == 1_500_000_000 and Timestamp.from_unix_ns(5).unix_ns == 5
    assert Timestamp(1_999_999_999).unix_seconds() == 1


def test_weekday_known_dates():
    for iso, wd in (("1970-01-01T00:00:00Z", 3), ("2000-01-01T00:00:00Z", 5), ("2026-12-12T00:00:00Z", 5),
                    ("2024-02-29T00:00:00Z", 3), ("1969-07-20T20:17:00Z", 6)):
        assert Timestamp.parse(iso).weekday() == wd, iso


# ================================================================================ clocks: wall, monotonic
def test_now_utc_tracks_the_system_clock():
    before = time.time_ns()
    t = tl.now_utc()
    after = time.time_ns()
    assert isinstance(t, Timestamp) and before <= t.unix_ns <= after
    assert before <= tl.now_ns() <= time.time_ns()
    assert Timestamp.parse(t.iso()).iso() == t.iso()


def test_monotonic_ms_never_decreases_and_advances_with_real_time():
    last = tl.monotonic_ms()
    for _ in range(20000):
        cur = tl.monotonic_ms()
        assert cur >= last
        last = cur
    a, ns_a = tl.monotonic_ms(), tl.monotonic_ns()
    tl.sleep(Duration.millis(60))
    assert tl.monotonic_ms() - a >= 59 and tl.monotonic_ns() - ns_a >= 60_000_000
    assert isinstance(tl.monotonic_ms(), int) and abs(tl.monotonic_ms() - time.monotonic_ns() // 10 ** 6) < 1000


def test_monotonic_is_clamped_even_if_the_underlying_clock_goes_backwards():
    readings = iter([100, 200, 150, 120, 300, 299, 301])
    src = TimeSource(mono_ns=lambda: next(readings) * 1_000_000)
    seen = [src.monotonic_ns() // 1_000_000 for _ in range(7)]
    assert seen == [100, 200, 200, 200, 300, 300, 301]
    prev = tl.set_time_source(src)
    assert prev is not src


def test_monotonic_is_thread_safe_and_ordered_per_thread():
    results = []

    def work():
        last, ok = 0, True
        for _ in range(3000):
            cur = tl.monotonic_ns()
            ok &= cur >= last
            last = cur
        results.append(ok)

    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert results == [True] * 8


def test_set_time_source_swaps_and_restores():
    fake = FakeSource()
    tl.set_time_source(fake)
    assert tl.now_ns() == fake.wall and tl.monotonic_ns() == fake.mono and tl.now_utc().unix_ns == fake.wall
    tl.set_time_source(None)
    assert tl.now_ns() != fake.wall


# ================================================================================ sleep
def test_real_sleep_lasts_at_least_the_requested_time():
    for ms in (1, 15, 60):
        t0 = time.perf_counter()
        assert tl.sleep(Duration.millis(ms)) is True
        elapsed = time.perf_counter() - t0
        assert elapsed >= ms / 1000 - 0.002, (ms, elapsed)      # perf_counter vs monotonic: 2ms tolerance
        assert elapsed < ms / 1000 + 1.0


def test_zero_sleep_returns_immediately_and_negative_sleep_is_an_error():
    t0 = time.perf_counter()
    assert tl.sleep(Duration.zero()) is True and time.perf_counter() - t0 < 0.05
    with pytest.raises(TimeError) as e:
        tl.sleep(Duration.millis(-1))
    assert code(e) == "NEGATIVE"
    for bad in (1, 0.5, "1s", None, 10 ** 9):
        with pytest.raises(TimeError) as e:
            tl.sleep(bad)
        assert code(e) == "BAD_TYPE"


def test_sleep_ms_helper():
    t0 = time.perf_counter()
    assert tl.sleep_ms(30) is True and time.perf_counter() - t0 >= 0.028
    with pytest.raises(TimeError):
        tl.sleep_ms(1.5)
    with pytest.raises(TimeError):
        tl.sleep_ms(-5)


def test_sleep_resleeps_when_the_os_wakes_early():
    fake = FakeSource(wake_fraction=0.4)      # every wake-up is only 40% of the way
    tl.set_time_source(fake)
    start = fake.mono
    assert tl.sleep(Duration.seconds(10)) is True
    assert fake.mono - start >= 10 * 10 ** 9           # the guarantee: at least the requested time
    assert len(fake.slept) > 3 and fake.slept == sorted(fake.slept, reverse=True)   # remaining time shrinks each loop


def test_sleep_does_not_oversleep_with_an_exact_clock():
    fake = FakeSource()
    tl.set_time_source(fake)
    start = fake.mono
    tl.sleep(Duration.millis(250))
    assert fake.mono - start == 250 * 10 ** 6 and len(fake.slept) == 1


def test_sleep_can_be_cancelled_mid_wait():
    ev = threading.Event()
    threading.Timer(0.05, ev.set).start()
    t0 = time.perf_counter()
    assert tl.sleep(Duration.seconds(30), cancel=ev) is False
    assert 0.03 < time.perf_counter() - t0 < 5


def test_sleep_with_an_already_set_event_returns_false_at_once():
    ev = threading.Event()
    ev.set()
    t0 = time.perf_counter()
    assert tl.sleep(Duration.seconds(30), cancel=ev) is False and time.perf_counter() - t0 < 0.5


def test_sleep_with_an_unset_event_completes_normally():
    assert tl.sleep(Duration.millis(20), cancel=threading.Event()) is True


def test_twenty_concurrent_sleepers_all_finish_in_parallel():
    t0 = time.perf_counter()
    done = []
    ts = [threading.Thread(target=lambda: done.append(tl.sleep(Duration.millis(100)))) for _ in range(20)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert done == [True] * 20 and time.perf_counter() - t0 < 1.5     # not 20 x 100ms in series


# ================================================================================ stopwatch / deadline / measure
def test_stopwatch_with_a_fake_clock():
    fake = FakeSource()
    sw = Stopwatch(fake)
    fake.mono += 5_000_000
    assert sw.elapsed() == Duration.millis(5) and sw.lap() == Duration.millis(5)
    fake.mono += 3_000_000
    assert sw.lap() == Duration.millis(3) and sw.elapsed() == Duration.millis(8)
    assert sw.restart() == Duration.millis(8) and sw.elapsed() == Duration.zero()


def test_deadline_with_a_fake_clock():
    fake = FakeSource()
    dl = Deadline.after(Duration.seconds(2), fake)
    assert not dl.expired() and dl.remaining() == Duration.seconds(2)
    fake.mono += 1_500_000_000
    assert not dl.expired() and dl.remaining() == Duration.millis(500)
    fake.mono += 500_000_000
    assert dl.expired() and dl.remaining() == Duration.zero()
    fake.mono += 10 ** 9
    assert dl.expired() and dl.remaining() == Duration.zero()      # never negative
    with pytest.raises(TimeError):
        Deadline.after(5)


def test_measure_returns_result_and_elapsed():
    result, took = tl.measure(lambda a, b=1: (tl.sleep(Duration.millis(30)), a + b)[1], 2, b=5)
    assert result == 7 and Duration.millis(30) <= took < Duration.seconds(5)


def test_real_stopwatch_ordering():
    sw = Stopwatch()
    a = sw.elapsed()
    tl.sleep(Duration.millis(20))      # raw time.sleep can wake ~15ms early on Windows; ours cannot
    b = sw.elapsed()
    assert b >= a and b >= Duration.millis(20)


def test_raw_os_sleep_may_wake_early_which_is_why_the_library_rechecks_the_clock():
    """Documents the platform behaviour the library exists to hide: the library never returns early, ever."""
    short = []
    for _ in range(40):
        t0 = tl.monotonic_ns()
        tl.sleep(Duration.millis(3))
        short.append(tl.monotonic_ns() - t0 < 3_000_000)
    assert not any(short)


# ================================================================================ registry surface
def test_exports_are_complete_and_callable():
    for name in ("Duration", "Timestamp", "Stopwatch", "Deadline", "now_utc", "monotonic_ms", "monotonic_ns", "sleep",
                 "sleep_ms", "measure"):
        assert name in tl.EXPORTS and callable(tl.EXPORTS[name])
    assert set(tl.__all__) >= set(tl.EXPORTS)


def test_self_demo_prints_the_pass_token(capsys):
    assert tl.main([]) == 0
    assert tl.PASS_TOKEN in capsys.readouterr().out


def main() -> int:
    rc = int(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
    if rc == 0:
        print("WHISP-086 PASS: time library - exact Duration math, calendar-correct Timestamps, monotonic clock, guaranteed sleep (pytest suite green)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
