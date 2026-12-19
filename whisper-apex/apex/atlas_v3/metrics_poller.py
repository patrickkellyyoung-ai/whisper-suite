"""Live poller for the ATLAS v3 ``/v1/atlas/metrics`` endpoint (APEX2-066).

Turns the endpoint's JSON into a validated ``Sample`` (tokens/s, time to first
token, VRAM used and total, KV-cache hit percentage), keeps a bounded rolling
history, and exposes a summary for the APEX Studio status strip.

I/O is injected: ``fetch`` returns the decoded JSON body, so the same code runs
against the live server or a recorded fixture. Malformed payloads raise
``MetricsError``; they are never coerced into zeros.
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Mapping

ENDPOINT_PATH = "/v1/atlas/metrics"


class MetricsError(ValueError):
    """Raised when a metrics payload is missing fields or out of range."""


@dataclass(frozen=True)
class Sample:
    timestamp: float
    tokens_per_s: float
    ttft_ms: float
    vram_used_mb: float
    vram_total_mb: float
    kv_hit_pct: float

    @property
    def vram_used_pct(self) -> float:
        return 100.0 * self.vram_used_mb / self.vram_total_mb


def _number(payload: Mapping[str, Any], key: str, lo: float, hi: float) -> float:
    if key not in payload:
        raise MetricsError(f"metrics payload missing {key!r}")
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricsError(f"{key!r} must be a number, got {type(value).__name__}")
    value = float(value)
    if value != value or not lo <= value <= hi:  # NaN or out of range
        raise MetricsError(f"{key!r}={value} outside [{lo}, {hi}]")
    return value


def parse_metrics(payload: Any, timestamp: float) -> Sample:
    """Validate one decoded ``/v1/atlas/metrics`` body into a ``Sample``."""
    if not isinstance(payload, Mapping):
        raise MetricsError("metrics payload is not a JSON object")
    vram_total = _number(payload, "vram_total_mb", 1.0, 1e9)
    vram_used = _number(payload, "vram_used_mb", 0.0, vram_total)
    return Sample(
        timestamp=timestamp,
        tokens_per_s=_number(payload, "tokens_per_s", 0.0, 1e6),
        ttft_ms=_number(payload, "ttft_ms", 0.0, 1e7),
        vram_used_mb=vram_used,
        vram_total_mb=vram_total,
        kv_hit_pct=_number(payload, "kv_hit_pct", 0.0, 100.0),
    )


class MetricsPoller:
    """Polls a metrics source and keeps the last ``history`` samples."""

    def __init__(
        self,
        fetch: Callable[[str], Any],
        history: int = 120,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if history < 1:
            raise ValueError("history must be >= 1")
        self._fetch = fetch
        self._clock = clock
        self._samples: Deque[Sample] = deque(maxlen=history)
        self._errors = 0
        self._lock = threading.Lock()

    def poll_once(self) -> Sample:
        """Fetch, validate and record one sample. Errors propagate and are counted."""
        try:
            body = self._fetch(ENDPOINT_PATH)
            sample = parse_metrics(body, self._clock())
        except Exception:
            with self._lock:
                self._errors += 1
            raise
        with self._lock:
            self._samples.append(sample)
        return sample

    def run(self, interval_s: float, stop: threading.Event,
            sleep: Callable[[float], None] = None, max_polls: int | None = None) -> int:
        """Poll until ``stop`` is set or ``max_polls`` is reached. Returns polls attempted."""
        if interval_s <= 0:
            raise ValueError("interval_s must be positive")
        do_sleep = sleep or stop.wait
        attempts = 0
        while not stop.is_set():
            if max_polls is not None and attempts >= max_polls:
                break
            attempts += 1
            try:
                self.poll_once()
            except (MetricsError, ConnectionError, TimeoutError):
                pass  # counted in self._errors; keep polling
            if stop.is_set():
                break
            if max_polls is not None and attempts >= max_polls:
                break
            do_sleep(interval_s)
        return attempts

    @property
    def error_count(self) -> int:
        with self._lock:
            return self._errors

    def latest(self) -> Sample | None:
        with self._lock:
            return self._samples[-1] if self._samples else None

    def snapshot(self) -> list[Sample]:
        with self._lock:
            return list(self._samples)

    def summary(self) -> dict[str, float]:
        """Mean and p95 of the rolling window, for the status strip."""
        window = self.snapshot()
        if not window:
            return {}
        tps = [s.tokens_per_s for s in window]
        ttft = [s.ttft_ms for s in window]
        kv = [s.kv_hit_pct for s in window]
        return {
            "samples": float(len(window)),
            "tokens_per_s_mean": statistics.fmean(tps),
            "ttft_ms_p95": _p95(ttft),
            "kv_hit_pct_mean": statistics.fmean(kv),
            "vram_used_mb": window[-1].vram_used_mb,
            "vram_total_mb": window[-1].vram_total_mb,
        }


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = max(int(-(-0.95 * len(ordered) // 1)), 1)
    return ordered[rank - 1]
