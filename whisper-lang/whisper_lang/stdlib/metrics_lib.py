"""Thread-safe counters, gauges and cumulative histograms with finite JSON export."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import math
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Metrics", "MetricError", "counter", "gauge", "histogram", "snapshot", "export_json"]
_NAME = re.compile(r"^[A-Za-z_:][A-Za-z0-9_:]*$")
_LABEL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
_Key = tuple[str, tuple[tuple[str, str], ...]]


class MetricError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _finite(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise MetricError("INVALID_VALUE", "metric values must be finite numbers")
    return float(value)


@dataclass(frozen=True)
class _Family:
    kind: str
    label_names: tuple[str, ...]
    bounds: tuple[float, ...]


@dataclass
class _Series:
    value: float = 0
    count: int = 0
    total: float = 0
    bucket_counts: list[int] = field(default_factory=list)


class Metrics:
    """A bounded registry; metric kind, label names and histogram bounds are fixed per family."""

    def __init__(self, max_series: int = 1000):
        if isinstance(max_series, bool) or not isinstance(max_series, int) or max_series < 1:
            raise MetricError("INVALID_INPUT", "max_series must be a positive integer")
        self.max_series = max_series
        self._lock = threading.RLock()
        self._families: dict[str, _Family] = {}
        self._series: dict[_Key, _Series] = {}

    def _resolve(self, name: str, labels: Mapping[str, str] | None, kind: str,
                 bounds: tuple[float, ...] = ()) -> _Series:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise MetricError("INVALID_NAME", "metric name must be an identifier")
        if labels is None:
            labels = {}
        if (not isinstance(labels, Mapping) or
                any(not isinstance(key, str) or not _LABEL.fullmatch(key) or not isinstance(value, str)
                    for key, value in labels.items())):
            raise MetricError("INVALID_LABELS", "labels must map identifier names to strings")
        ordered = tuple(sorted(labels.items()))
        key = (name, ordered)
        family = _Family(kind, tuple(label for label, _ in ordered), bounds)
        previous = self._families.get(name)
        if previous is not None and previous != family:
            raise MetricError("SCHEMA_CONFLICT", "metric kind, label names and buckets cannot change")
        if key not in self._series:
            if len(self._series) >= self.max_series:
                raise MetricError("SERIES_LIMIT", "metric series capacity reached")
            self._families[name] = family
            self._series[key] = _Series(bucket_counts=[0] * len(bounds))
        return self._series[key]

    def counter(self, name: str, amount: float = 1, *, labels: Mapping[str, str] | None = None) -> float:
        amount = _finite(amount)
        if amount < 0:
            raise MetricError("COUNTER_DECREASE", "counter increments cannot be negative")
        with self._lock:
            series = self._resolve(name, labels, "counter")
            value = _finite(series.value + amount)
            series.value = value
            return value

    def gauge(self, name: str, value: float, *, labels: Mapping[str, str] | None = None) -> float:
        value = _finite(value)
        with self._lock:
            self._resolve(name, labels, "gauge").value = value
        return value

    def histogram(self, name: str, value: float, *, labels: Mapping[str, str] | None = None,
                  buckets: tuple[float, ...] | list[float] = _DEFAULT_BUCKETS) -> None:
        value = _finite(value)
        if not isinstance(buckets, (tuple, list)):
            raise MetricError("INVALID_BUCKETS", "buckets must be a tuple or list")
        bounds = tuple(_finite(bound) for bound in buckets)
        if any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise MetricError("INVALID_BUCKETS", "bucket bounds must be strictly increasing")
        with self._lock:
            series = self._resolve(name, labels, "histogram", bounds)
            total = _finite(series.total + value)
            series.total = total
            series.count += 1
            for index, bound in enumerate(bounds):
                if value <= bound:
                    series.bucket_counts[index] += 1

    def snapshot(self) -> dict:
        with self._lock:
            result = []
            for (name, labels), series in sorted(self._series.items()):
                family = self._families[name]
                item: dict[str, object] = {"name": name, "type": family.kind, "labels": dict(labels)}
                if family.kind == "histogram":
                    item.update({
                        "count": series.count, "sum": series.total,
                        "buckets": [{"le": bound, "count": count}
                                    for bound, count in zip(family.bounds, series.bucket_counts)]
                                   + [{"le": "+Inf", "count": series.count}],
                    })
                else:
                    item["value"] = series.value
                result.append(item)
            return {"series_count": len(result), "series": result}

    def export_json(self) -> str:
        return json.dumps(self.snapshot(), sort_keys=True, separators=(",", ":"), allow_nan=False)


_DEFAULT = Metrics()


def counter(name: str, amount: float = 1, *, labels: Mapping[str, str] | None = None) -> float:
    return _DEFAULT.counter(name, amount, labels=labels)


def gauge(name: str, value: float, *, labels: Mapping[str, str] | None = None) -> float:
    return _DEFAULT.gauge(name, value, labels=labels)


def histogram(name: str, value: float, *, labels: Mapping[str, str] | None = None,
              buckets: tuple[float, ...] | list[float] = _DEFAULT_BUCKETS) -> None:
    _DEFAULT.histogram(name, value, labels=labels, buckets=buckets)


def snapshot() -> dict:
    return _DEFAULT.snapshot()


def export_json() -> str:
    return _DEFAULT.export_json()


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_449_metrics.py"), "-q"])
    if result == 0:
        print("WHISP_449_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
