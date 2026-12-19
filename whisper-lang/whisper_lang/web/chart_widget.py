"""Interactive chart widget for Whisper web apps (WHISP-476).

web.chart(data, kind="line" | "bar") renders dependency-free inline SVG with
axes, gridlines, labelled points or bars, and per-datum hover titles.
"""
from __future__ import annotations

import html
from typing import Iterable, Sequence

_VALID_KINDS = ("line", "bar")
_WIDTH = 480
_HEIGHT = 280
_PAD_L, _PAD_R, _PAD_T, _PAD_B = 48, 16, 16, 40


def _coerce(data: Iterable) -> list[tuple[str, float]]:
    """Accept a list of numbers, a list of (label, value) pairs, or a dict."""
    if isinstance(data, dict):
        items = list(data.items())
    else:
        items = []
        for i, item in enumerate(data):
            if isinstance(item, (tuple, list)) and len(item) == 2:
                items.append((item[0], item[1]))
            else:
                items.append((str(i), item))
    out: list[tuple[str, float]] = []
    for label, value in items:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"chart values must be numeric, got {value!r}")
        out.append((str(label), float(value)))
    if not out:
        raise ValueError("chart requires at least one data point")
    return out


def _scale(values: Sequence[float]) -> tuple[float, float]:
    lo = min(0.0, min(values))
    hi = max(0.0, max(values))
    if hi == lo:
        hi = lo + 1.0
    return lo, hi


def chart(data, kind: str = "line", widget_id: str = "chart", title: str = "") -> str:
    """Render an interactive SVG line or bar chart for ``data``."""
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")
    points = _coerce(data)
    labels = [p[0] for p in points]
    values = [p[1] for p in points]
    lo, hi = _scale(values)

    plot_w = _WIDTH - _PAD_L - _PAD_R
    plot_h = _HEIGHT - _PAD_T - _PAD_B
    n = len(values)

    def y_of(v: float) -> float:
        return _PAD_T + plot_h * (1 - (v - lo) / (hi - lo))

    parts: list[str] = []
    # Gridlines and y-axis ticks (5 steps).
    for step in range(5):
        frac = step / 4
        v = lo + (hi - lo) * frac
        y = y_of(v)
        parts.append(f'<line x1="{_PAD_L}" y1="{y:.1f}" x2="{_WIDTH - _PAD_R}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{_PAD_L - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11">{v:g}</text>')

    if kind == "bar":
        slot = plot_w / n
        bar_w = slot * 0.7
        zero_y = y_of(0.0)
        for i, (label, v) in enumerate(points):
            x = _PAD_L + i * slot + (slot - bar_w) / 2
            top = y_of(v)
            h = abs(zero_y - top)
            y = min(top, zero_y)
            tip = html.escape(f"{label}: {v:g}", quote=True)
            parts.append(
                f'<rect class="wh-bar" data-index="{i}" x="{x:.1f}" y="{y:.1f}" '
                f'width="{bar_w:.1f}" height="{h:.1f}" fill="#4a7bd1"><title>{tip}</title></rect>'
            )
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{_HEIGHT - _PAD_B + 16}" text-anchor="middle" font-size="11">'
                f"{html.escape(label)}</text>"
            )
    else:
        coords = []
        step_x = plot_w / (n - 1) if n > 1 else 0.0
        for i, (label, v) in enumerate(points):
            x = _PAD_L + (i * step_x if n > 1 else plot_w / 2)
            coords.append((x, y_of(v), label, v, i))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, *_ in coords)
        parts.append(f'<polyline class="wh-line" points="{poly}" fill="none" stroke="#4a7bd1" stroke-width="2"/>')
        for x, y, label, v, i in coords:
            tip = html.escape(f"{label}: {v:g}", quote=True)
            parts.append(
                f'<circle class="wh-point" data-index="{i}" cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#4a7bd1">'
                f"<title>{tip}</title></circle>"
            )
            parts.append(
                f'<text x="{x:.1f}" y="{_HEIGHT - _PAD_B + 16}" text-anchor="middle" font-size="11">'
                f"{html.escape(label)}</text>"
            )

    esc_id = html.escape(widget_id, quote=True)
    esc_title = html.escape(title)
    head = f'<h3 class="wh-chart-title">{esc_title}</h3>' if title else ""
    return (
        f'{head}<svg id="{esc_id}" data-wh-widget="chart" data-wh-kind="{kind}" '
        f'viewBox="0 0 {_WIDTH} {_HEIGHT}" width="{_WIDTH}" height="{_HEIGHT}" role="img">'
        + "".join(parts)
        + "</svg>"
    )


def main() -> int:
    print(chart([1, 3, 2], kind="line", widget_id="demo_line"))
    print(chart({"a": 4, "b": -2}, kind="bar", widget_id="demo_bar"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
