"""KPI metric card and sparkline (WHISP-487).

``metric`` renders one card: a label, a value, an optional delta, and an
inline SVG sparkline scaled to the series. The markup is escaped.
"""
from __future__ import annotations

import html
import sys
from typing import Optional, Sequence


if __name__ == "__main__" and sys.path:
    sys.path.pop(0)


class MetricError(ValueError):
    pass


def _sparkline(series: Sequence[float], width: int = 120, height: int = 32) -> str:
    if len(series) < 2:
        raise MetricError("sparkline needs at least two values")
    numbers = [float(item) for item in series]
    low = min(numbers)
    high = max(numbers)
    span = high - low
    points = []
    last = len(numbers) - 1
    for index, value in enumerate(numbers):
        x = 0 if last == 0 else round(index * (width - 1) / last, 2)
        if span == 0:
            y = round((height - 1) / 2, 2)
        else:
            y = round((height - 1) - ((value - low) / span) * (height - 1), 2)
        points.append(f"{x},{y}")
    polyline = " ".join(points)
    return (
        f'<svg class="sparkline" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="sparkline">'
        f'<polyline fill="none" stroke="currentColor" stroke-width="1.5" points="{polyline}"/>'
        f"</svg>"
    )


def metric(label: str, value, series: Sequence[float], *, delta: Optional[float] = None, unit: str = "") -> str:
    if not isinstance(label, str) or not label.strip():
        raise MetricError("label is required")
    if not isinstance(series, (list, tuple)):
        raise MetricError("series must be a list")
    text = html.escape(label.strip())
    shown = html.escape(str(value))
    unit_html = f'<span class="unit">{html.escape(unit)}</span>' if unit else ""
    delta_html = ""
    if delta is not None:
        direction = "up" if delta > 0 else "down" if delta < 0 else "flat"
        sign = "+" if delta > 0 else ""
        delta_html = f'<span class="delta" data-direction="{direction}">{sign}{html.escape(str(delta))}</span>'
    spark = _sparkline(series)
    return (
        f'<article class="metric-card"><h3>{text}</h3>'
        f'<p class="value">{shown}{unit_html}</p>{delta_html}{spark}</article>'
    )


def _self_test() -> None:
    card = metric("Requests", 120, [2, 4, 3, 8], delta=3, unit="rpm")
    assert "Requests" in card
    assert "120" in card
    assert 'data-direction="up"' in card
    assert "+3" in card
    assert "<polyline" in card
    flat = metric("Idle", 1, [5, 5, 5], delta=0)
    assert 'data-direction="flat"' in flat
    down = metric("Errors", 2, [3, 1], delta=-1)
    assert 'data-direction="down"' in down
    safe = metric("<script>", 1, [1, 2])
    assert "<script>" not in safe
    assert "&lt;script&gt;" in safe
    try:
        metric("", 1, [1, 2])
        raise AssertionError("blank label must fail")
    except MetricError:
        pass
    try:
        metric("Only", 1, [4])
        raise AssertionError("one-point series must fail")
    except MetricError:
        pass
    print("WHISP_487_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("metric_widget.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
