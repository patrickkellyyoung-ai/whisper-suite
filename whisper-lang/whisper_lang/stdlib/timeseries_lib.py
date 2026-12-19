"""WHISP-438: std.timeseries - rolling windows, resample & anomaly detect.

A dependency-free time-series container (points kept sorted by
timestamp; timestamps are epoch seconds as floats, or ``datetime``
objects converted via ``.timestamp()``):

>>> ts = TimeSeries.from_pairs([(0, 1.0), (10, 3.0), (20, 5.0)])
... ts.rolling(2, agg="mean").values()
[2.0, 4.0]
... ts.resample(15, agg="sum").points()
[(0.0, 4.0), (15.0, 5.0)]
... ts.anomaly_detect(threshold=2.0)     # global z-score by default

Rolling statistics are right-aligned (each output point carries the
timestamp of the last point in its window).  Resampling buckets by
floor((t - origin) / bucket) and labels buckets by their start.
Anomaly detection offers global/rolling z-scores and a robust
median/MAD variant; anomalies report their score so thresholds are
auditable.
"""
from __future__ import annotations

import bisect
import math
import statistics
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Optional, Union

__all__ = ["TimeSeries", "Anomaly"]

_AGGS = ("mean", "sum", "min", "max", "std", "count", "median")


def _to_ts(value) -> float:
    if isinstance(value, datetime):
        return float(value.timestamp())
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"timestamp must be a number or datetime, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError("timestamp must be finite")
    return f


def _to_val(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value must be a number, got {type(value).__name__}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError("value must be finite")
    return f


def _aggregate(vals: list, agg: str) -> float:
    if agg == "mean":
        return sum(vals) / len(vals)
    if agg == "sum":
        return float(sum(vals))
    if agg == "min":
        return float(min(vals))
    if agg == "max":
        return float(max(vals))
    if agg == "std":
        return statistics.pstdev(vals) if len(vals) > 1 else 0.0
    if agg == "median":
        return float(statistics.median(vals))
    if agg == "count":
        return float(len(vals))
    raise ValueError(f"agg must be one of {_AGGS}, got {agg!r}")


@dataclass(frozen=True)
class Anomaly:
    ts: float
    value: float
    score: float


class TimeSeries:
    """Sorted (timestamp, value) points with rolling/resample analytics."""

    def __init__(self, points=None, name: str = ""):
        self.name = name
        self._ts: list = []
        self._vs: list = []
        if points:
            for ts, v in points:
                self.add(ts, v)

    @classmethod
    def from_pairs(cls, pairs, name: str = "") -> "TimeSeries":
        return cls(pairs, name=name)

    # -- storage --
    def add(self, ts, value) -> None:
        t, v = _to_ts(ts), _to_val(value)
        i = bisect.bisect_right(self._ts, t)
        self._ts.insert(i, t)
        self._vs.insert(i, v)

    def extend(self, points) -> None:
        for ts, v in points:
            self.add(ts, v)

    def __len__(self) -> int:
        return len(self._ts)

    def __bool__(self) -> bool:
        return bool(self._ts)

    def points(self) -> list:
        return list(zip(self._ts, self._vs))

    def values(self) -> list:
        return list(self._vs)

    def timestamps(self) -> list:
        return list(self._ts)

    def __repr__(self):
        return f"TimeSeries(name={self.name!r}, n={len(self)})"

    # -- transforms --
    def rolling(self, window: int, agg: str = "mean",
                min_periods: int = 1) -> "TimeSeries":
        """Right-aligned rolling aggregate over the last `window` points."""
        if agg not in _AGGS:
            raise ValueError(f"agg must be one of {_AGGS}, got {agg!r}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not 1 <= min_periods <= window:
            raise ValueError("min_periods must be in [1, window]")
        out = TimeSeries(name=self.name + f"-roll{window}-{agg}")
        for i in range(len(self._vs)):
            lo = max(0, i - window + 1)
            chunk = self._vs[lo:i + 1]
            if len(chunk) >= min_periods:
                out.add(self._ts[i], _aggregate(chunk, agg))
        return out

    def rolling_time(self, seconds: float, agg: str = "mean") -> "TimeSeries":
        """Trailing time-window aggregate: points with t in (now-s, now]."""
        if agg not in _AGGS:
            raise ValueError(f"agg must be one of {_AGGS}, got {agg!r}")
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"seconds must be positive and finite, got {seconds!r}")
        out = TimeSeries(name=self.name + "-rollt")
        lo_idx = 0
        for i, t in enumerate(self._ts):
            while self._ts[lo_idx] <= t - seconds:
                lo_idx += 1
            out.add(t, _aggregate(self._vs[lo_idx:i + 1], agg))
        return out

    def resample(self, bucket: float, agg: str = "mean",
                 origin: float = 0.0) -> "TimeSeries":
        """Bucket points into fixed-width intervals starting at `origin`."""
        if agg not in _AGGS:
            raise ValueError(f"agg must be one of {_AGGS}, got {agg!r}")
        if not math.isfinite(bucket) or bucket <= 0:
            raise ValueError(f"bucket must be positive and finite, got {bucket!r}")
        buckets: dict = {}
        for t, v in zip(self._ts, self._vs):
            key = math.floor((t - origin) / bucket)
            buckets.setdefault(key, []).append(v)
        out = TimeSeries(name=self.name + "-resampled")
        for key in sorted(buckets):
            out.add(origin + key * bucket, _aggregate(buckets[key], agg))
        return out

    def diff(self, periods: int = 1) -> "TimeSeries":
        """First differences; leading `periods` points are dropped."""
        if periods < 1:
            raise ValueError(f"periods must be >= 1, got {periods}")
        out = TimeSeries(name=self.name + "-diff")
        for i in range(periods, len(self._vs)):
            out.add(self._ts[i], self._vs[i] - self._vs[i - periods])
        return out

    def pct_change(self, periods: int = 1) -> "TimeSeries":
        """Fractional change; points whose base is 0 are dropped."""
        if periods < 1:
            raise ValueError(f"periods must be >= 1, got {periods}")
        out = TimeSeries(name=self.name + "-pct")
        for i in range(periods, len(self._vs)):
            base = self._vs[i - periods]
            if base != 0.0:
                out.add(self._ts[i], (self._vs[i] - base) / base)
        return out

    def downsample(self, max_points: int) -> "TimeSeries":
        """Mean-bucket downsample to at most `max_points` points (by span)."""
        if max_points < 1:
            raise ValueError(f"max_points must be >= 1, got {max_points}")
        if len(self) <= max_points:
            return TimeSeries(self.points(), name=self.name)
        # contiguous chunk means: at most max_points outputs, first ts per chunk
        chunk = -(-len(self._vs) // max_points)
        out = TimeSeries(name=self.name + "-downsampled")
        for i in range(0, len(self._vs), chunk):
            seg = self._vs[i:i + chunk]
            out.add(self._ts[i], sum(seg) / len(seg))
        return out

    # -- summaries / anomalies --
    def describe(self) -> dict:
        if not self._vs:
            raise ValueError("describe() of an empty TimeSeries")
        return {
            "count": len(self._vs),
            "min": min(self._vs),
            "max": max(self._vs),
            "mean": sum(self._vs) / len(self._vs),
            "std": statistics.pstdev(self._vs) if len(self._vs) > 1 else 0.0,
            "median": float(statistics.median(self._vs)),
            "first_ts": self._ts[0],
            "last_ts": self._ts[-1],
        }

    def anomaly_detect(self, threshold: float = 3.0, method: str = "zscore",
                       window: Optional[int] = None) -> list:
        """Flag points whose |score| exceeds `threshold`.

        method="zscore": (x-mean)/pstdev over the whole series, or over
        a trailing `window` of points (including the point itself)
        when window is given.  method="mad": robust score
        0.6745*(x-median)/MAD over the whole series (window ignored).
        Constant series never flag.
        """
        if threshold <= 0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        if method not in ("zscore", "mad"):
            raise ValueError(f"method must be 'zscore' or 'mad', got {method!r}")
        if window is not None and window < 2:
            raise ValueError("window must be >= 2 when given")
        out: list = []
        if method == "mad":
            if len(self._vs) < 3:
                return out
            med = statistics.median(self._vs)
            mad = statistics.median([abs(v - med) for v in self._vs])
            if mad == 0:
                return out
            for t, v in zip(self._ts, self._vs):
                score = 0.6745 * (v - med) / mad
                if abs(score) > threshold:
                    out.append(Anomaly(t, v, score))
            return out
        # zscore
        for i, (t, v) in enumerate(zip(self._ts, self._vs)):
            if window is None:
                chunk = self._vs
            else:
                chunk = self._vs[max(0, i - window + 1):i + 1]
                if len(chunk) < 2:
                    continue
            sd = statistics.pstdev(chunk) if len(chunk) > 1 else 0.0
            if sd == 0:
                continue
            score = (v - sum(chunk) / len(chunk)) / sd
            if abs(score) > threshold:
                out.append(Anomaly(t, v, score))
        return out
