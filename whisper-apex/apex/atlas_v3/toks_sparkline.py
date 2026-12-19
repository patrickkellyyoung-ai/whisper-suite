"""Streaming token-rate live sparkline for the Studio UI (APEX2-082-R2).

``TokenRateSeries`` keeps a rolling window of fixed-width time buckets. Each
generated token is recorded into the bucket for its timestamp, and ``rates()``
returns tokens/second per bucket, oldest first, with empty buckets as 0.0 so a
stall shows as a drop, not a gap.

Rendering:
  * ``sparkline(values)`` -> a Unicode block string scaled to the series' own
    min..max (a flat series renders as the lowest block, not noise).
  * ``svg_polyline(values, width, height)`` -> points for an inline SVG polyline.

The clock is injectable so tests are deterministic.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Deque, List, Optional, Sequence, Tuple

BLOCKS = "▁▂▃▄▅▆▇█"


class SparklineError(Exception):
    """Raised for invalid window configuration or out-of-order recording."""


class TokenRateSeries:
    def __init__(
        self,
        window_s: float = 60.0,
        bucket_s: float = 1.0,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        if bucket_s <= 0 or window_s <= 0:
            raise SparklineError("window_s and bucket_s must be positive")
        if window_s < bucket_s:
            raise SparklineError("window_s must be at least one bucket")
        self._bucket_s = float(bucket_s)
        self._n = int(round(window_s / bucket_s))
        self._clock = clock or time.monotonic
        # Deque of [bucket_index, token_count], oldest first.
        self._buckets: Deque[List[float]] = deque()
        self._last_t: Optional[float] = None
        self.total_tokens = 0

    def _bucket_index(self, t: float) -> int:
        return int(t // self._bucket_s)

    def _prune(self, current_index: int) -> None:
        cutoff = current_index - self._n + 1
        while self._buckets and self._buckets[0][0] < cutoff:
            self._buckets.popleft()

    def record(self, count: int = 1, at: Optional[float] = None) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise SparklineError("count must be a positive integer")
        t = self._clock() if at is None else float(at)
        if self._last_t is not None and t < self._last_t:
            raise SparklineError("timestamps must not go backwards")
        self._last_t = t
        idx = self._bucket_index(t)
        if self._buckets and self._buckets[-1][0] == idx:
            self._buckets[-1][1] += count
        else:
            self._buckets.append([idx, float(count)])
        self.total_tokens += count
        self._prune(idx)

    def rates(self, now: Optional[float] = None) -> List[float]:
        """Tokens/second for each bucket in the window, oldest first, ending at ``now``."""
        t = self._clock() if now is None else float(now)
        current = self._bucket_index(t)
        self._prune(current)
        counts = {idx: c for idx, c in self._buckets}
        out = []
        for idx in range(current - self._n + 1, current + 1):
            out.append(counts.get(idx, 0.0) / self._bucket_s)
        return out


def sparkline(values: Sequence[float]) -> str:
    if not values:
        return ""
    lo, hi = min(values), max(values)
    if hi <= lo:
        return BLOCKS[0] * len(values)
    span = hi - lo
    top = len(BLOCKS) - 1
    chars = []
    for v in values:
        level = int(round((v - lo) / span * top))
        chars.append(BLOCKS[max(0, min(top, level))])
    return "".join(chars)


def svg_polyline(values: Sequence[float], width: float = 200.0, height: float = 40.0) -> str:
    """Return the ``points`` attribute for an SVG polyline, y inverted so higher = up."""
    if not values:
        return ""
    if width <= 0 or height <= 0:
        raise SparklineError("width and height must be positive")
    width, height = float(width), float(height)
    n = len(values)
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    step = width / (n - 1) if n > 1 else 0.0
    pts: List[Tuple[float, float]] = []
    for i, v in enumerate(values):
        x = i * step
        y = height - ((v - lo) / span) * height if hi > lo else height
        pts.append((round(x, 2), round(y, 2)))
    return " ".join(f"{x},{y}" for x, y in pts)


def main() -> int:
    now = [0.0]
    series = TokenRateSeries(window_s=4, bucket_s=1, clock=lambda: now[0])
    for t, n in [(0.2, 2), (1.1, 4), (1.5, 2), (3.9, 8)]:
        series.record(n, at=t)
    rates = series.rates(now=3.99)
    assert rates == [2.0, 6.0, 0.0, 8.0], rates
    assert sparkline(rates) == "▃▆▁█", sparkline(rates)
    print("toks_sparkline self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
