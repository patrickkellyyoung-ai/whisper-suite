"""WHISP-438 acceptance: std.timeseries rolling/resample/anomaly.

Run: python tests/v02/test_whisp_438_timeseries.py
"""
from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.timeseries_lib import TimeSeries  # noqa: E402


def series(vals, step=10.0, start=0.0):
    return TimeSeries.from_pairs([(start + i * step, float(v))
                                  for i, v in enumerate(vals)])


def test_storage_sorted_and_datetime():
    ts = TimeSeries()
    ts.add(30, 3.0)
    ts.add(10, 1.0)
    ts.add(20, 2.0)
    assert ts.timestamps() == [10.0, 20.0, 30.0]
    assert ts.values() == [1.0, 2.0, 3.0] and len(ts) == 3
    dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts2 = TimeSeries.from_pairs([(dt, 5.0)])
    assert ts2.timestamps() == [dt.timestamp()]


def test_rolling_mean_sum_min_max():
    ts = series([1, 2, 3, 4, 5])
    assert ts.rolling(3, "mean").values() == [1.0, 1.5, 2.0, 3.0, 4.0]
    assert ts.rolling(3, "sum").values() == [1.0, 3.0, 6.0, 9.0, 12.0]
    m = ts.rolling(3, "max")
    assert m.values() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert m.timestamps() == ts.timestamps()  # right-aligned
    assert ts.rolling(2, "std").values()[0] == 0.0
    assert ts.rolling(3, "mean", min_periods=3).values() == [2.0, 3.0, 4.0]
    assert ts.rolling(1).values() == ts.values()


def test_rolling_time_window():
    ts = TimeSeries.from_pairs([(0, 1.0), (5, 2.0), (12, 3.0), (20, 4.0)])
    out = ts.rolling_time(10, "sum")
    # t=0:[1]=1; t=5:( -5,5]=1+2=3; t=12:(2,12]=2+3=5; t=20:(10,20]=3+4=7
    assert out.values() == [1.0, 3.0, 5.0, 7.0], out.values()
    out2 = ts.rolling_time(6, "mean")
    assert out2.values() == [1.0, 1.5, 3.0, 4.0]


def test_resample_buckets():
    ts = TimeSeries.from_pairs([(0, 1.0), (5, 3.0), (15, 5.0), (25, 7.0)])
    r = ts.resample(15, agg="sum")
    assert r.points() == [(0.0, 4.0), (15.0, 12.0)], r.points()
    r2 = ts.resample(10, agg="mean")
    assert r2.points() == [(0.0, 2.0), (10.0, 5.0), (20.0, 7.0)], r2.points()
    # origin shifts bucket boundaries
    r3 = series([1, 2, 3, 4], step=10).resample(20, agg="count", origin=5.0)
    # buckets start at origin+k*20: t=0 -> -15 (1 pt), t=10,20 -> 5 (2 pts), t=30 -> 25 (1 pt)
    assert r3.points() == [(-15.0, 1.0), (5.0, 2.0), (25.0, 1.0)], r3.points()


def test_diff_and_pct_change():
    ts = series([10, 15, 15, 30])
    assert ts.diff().values() == [5.0, 0.0, 15.0]
    assert ts.diff(2).values() == [5.0, 15.0]
    assert ts.pct_change().values() == [0.5, 0.0, 1.0]
    z = series([0, 5, 10])
    assert z.pct_change().values() == [1.0]  # base-0 point dropped
    assert series([1]).diff().values() == []


def test_describe():
    d = series([2, 4, 6]).describe()
    assert d["count"] == 3 and d["min"] == 2.0 and d["max"] == 6.0
    assert d["mean"] == 4.0 and d["median"] == 4.0
    assert abs(d["std"] - math.sqrt(8 / 3)) < 1e-12
    assert d["first_ts"] == 0.0 and d["last_ts"] == 20.0


def test_downsample():
    ts = series(list(range(100)), step=1.0)
    small = ts.downsample(10)
    assert len(small) <= 10
    vals = small.values()
    assert vals == sorted(vals) and vals[0] < vals[-1]
    same = ts.downsample(200)
    assert same.values() == ts.values()


def test_anomaly_zscore_global():
    ts = series([10.0] * 20 + [100.0])
    hits = ts.anomaly_detect(threshold=3.0)
    assert len(hits) == 1 and hits[0].value == 100.0 and hits[0].ts == 200.0
    assert hits[0].score > 3.0
    # constant series never flags
    assert series([5.0] * 10).anomaly_detect() == []
    # no outliers in a tidy series at strict threshold
    assert series([1, 2, 3, 4, 5, 6, 7, 8]).anomaly_detect(threshold=3.0) == []


def test_anomaly_rolling_window():
    ts = series([10.0] * 10 + [50.0] + [10.0] * 5)
    hits = ts.anomaly_detect(threshold=1.9, window=5)  # spike z = 32/16 = 2.0 incl. itself
    assert any(h.value == 50.0 for h in hits), hits


def test_anomaly_mad_robust():
    ts = series([10.0, 11.0, 9.0, 10.0, 12.0, 9.0, 10.0, 11.0, 10.0, 200.0])
    hits = ts.anomaly_detect(threshold=3.5, method="mad")
    assert [h.value for h in hits] == [200.0], hits
    assert hits[0].score > 3.5
    # mad==0 (majority identical) returns nothing rather than dividing by zero
    assert series([7.0] * 9 + [99.0]).anomaly_detect(method="mad") == []


def test_errors():
    ts = series([1, 2, 3])
    for fn in (
        lambda: ts.add("soon", 1.0),
        lambda: ts.add(1.0, float("nan")),
        lambda: ts.add(float("inf"), 1.0),
        lambda: ts.add(1.0, "big"),
        lambda: ts.rolling(0),
        lambda: ts.rolling(2, agg="median2"),
        lambda: ts.rolling(3, min_periods=4),
        lambda: ts.rolling_time(0),
        lambda: ts.rolling_time(-5),
        lambda: ts.resample(0),
        lambda: ts.diff(0),
        lambda: ts.pct_change(-1),
        lambda: ts.downsample(0),
        lambda: ts.anomaly_detect(threshold=0),
        lambda: ts.anomaly_detect(method="boxplot"),
        lambda: ts.anomaly_detect(window=1),
        lambda: TimeSeries().describe(),
    ):
        try:
            fn()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("expected ValueError/TypeError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-438 PASS: std.timeseries ({len(tests)} tests) - rolling/resample/anomaly")
    print("WHISP438_TIMESERIES_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
