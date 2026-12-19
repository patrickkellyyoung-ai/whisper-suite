"""WHISP-439: std.plot - dependency-free SVG/HTML chart generator.

Line, bar, scatter and histogram charts rendered as standalone SVG
strings (no JavaScript, no third-party packages), plus an HTML
wrapper and a file saver:

>>> svg = line_chart([("growth", [1, 2, 3], [10, 25, 40])], title="Sales")
>>> svg = bar_chart({"EU": 10, "US": 20})
>>> svg = scatter_chart([1, 2, 3], [4, 5, 9])
>>> svg = histogram_chart([1, 1, 2, 3, 3, 3], bins=3)
>>> html = to_html(svg, title="Report")

Design notes: nice-number axis ticks (1/2/5x10^k steps), all user text
XML-escaped, non-finite points dropped from line/scatter series,
negative bar values supported against a zero baseline, deterministic
output for identical inputs.
"""
from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Optional, Sequence, Union

__all__ = [
    "line_chart", "bar_chart", "scatter_chart", "histogram_chart",
    "to_html", "save", "PALETTE",
]

PALETTE = ("#2563eb", "#dc2626", "#059669", "#d97706",
           "#7c3aed", "#0891b2", "#db2777", "#4d7c0f")

_FONT = "font-family=\"Segoe UI, Arial, sans-serif\""


def _fmt(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.4g}"


def _esc(text) -> str:
    return html.escape(str(text), quote=True)


def _finite_pairs(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)
           if math.isfinite(float(x)) and math.isfinite(float(y))]
    return pts


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list:
    if not (math.isfinite(vmin) and math.isfinite(vmax)):
        raise ValueError("axis range must be finite")
    if vmin == vmax:
        vmin -= 1.0
        vmax += 1.0
    raw = (vmax - vmin) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    for step_mul in (1, 2, 5, 10):
        step = step_mul * magnitude
        if raw <= step:
            break
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks = []
    v = lo
    while v <= hi + step * 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks


class _Canvas:
    def __init__(self, width, height, title):
        self.width, self.height = int(width), int(height)
        self.title = title
        self.left, self.right = 70, self.width - 20
        self.top, self.bottom = 45, self.height - 55
        self.parts: list = []

    def open(self):
        self.parts.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" '
            f'height="{self.height}" viewBox="0 0 {self.width} {self.height}" {_FONT} '
            f'role="img">')
        self.parts.append(
            f'<rect x="0" y="0" width="{self.width}" height="{self.height}" fill="#ffffff"/>')
        if self.title:
            self.parts.append(
                f'<text x="{self.width / 2}" y="28" text-anchor="middle" '
                f'font-size="17" font-weight="600">{_esc(self.title)}</text>')

    def axes(self, y_ticks, x_labels, xlabel="", ylabel="", grid=True):
        l, r, t, b = self.left, self.right, self.top, self.bottom
        vmin, vmax = y_ticks[0], y_ticks[-1]
        for tick in y_ticks:
            y = self._y(tick, vmin, vmax)
            if grid:
                self.parts.append(
                    f'<line x1="{l}" y1="{_fmt(y)}" x2="{r}" y2="{_fmt(y)}" '
                    f'stroke="#e5e7eb" stroke-width="1"/>')
            self.parts.append(
                f'<text x="{l - 8}" y="{_fmt(y + 4)}" text-anchor="end" '
                f'font-size="11" fill="#374151">{_esc(_fmt(tick))}</text>')
        self.parts.append(
            f'<line x1="{l}" y1="{t}" x2="{l}" y2="{b}" stroke="#9ca3af"/>')
        self.parts.append(
            f'<line x1="{l}" y1="{b}" x2="{r}" y2="{b}" stroke="#9ca3af"/>')
        for label, x in x_labels:
            self.parts.append(
                f'<text x="{_fmt(x)}" y="{b + 18}" text-anchor="middle" '
                f'font-size="11" fill="#374151">{_esc(label)}</text>')
        if xlabel:
            self.parts.append(
                f'<text x="{(l + r) / 2}" y="{self.height - 8}" text-anchor="middle" '
                f'font-size="12">{_esc(xlabel)}</text>')
        if ylabel:
            cy = (t + b) / 2
            self.parts.append(
                f'<text x="16" y="{_fmt(cy)}" text-anchor="middle" font-size="12" '
                f'transform="rotate(-90 16 {_fmt(cy)})">{_esc(ylabel)}</text>')

    def _y(self, v, vmin, vmax):
        return self.bottom - (v - vmin) / (vmax - vmin) * (self.bottom - self.top)

    def _x(self, v, vmin, vmax):
        if vmax == vmin:
            return (self.left + self.right) / 2
        return self.left + (v - vmin) / (vmax - vmin) * (self.right - self.left)

    def finish(self):
        self.parts.append("</svg>")
        return "\n".join(self.parts)


def _parse_series(series) -> list:
    """[(label, [(x, y), ...])] from (label, ys) or (label, xs, ys)."""
    out = []
    for entry in series:
        if len(entry) == 2:
            label, ys = entry
            xs = list(range(len(ys)))
        elif len(entry) == 3:
            label, xs, ys = entry
        else:
            raise ValueError("series entries must be (label, ys) or (label, xs, ys)")
        if len(xs) != len(ys):
            raise ValueError(f"series {label!r}: xs/ys length mismatch")
        pts = _finite_pairs(xs, ys)
        if not pts:
            raise ValueError(f"series {label!r} has no finite points")
        out.append((str(label), pts))
    if not out:
        raise ValueError("at least one series is required")
    return out


def line_chart(series, title="", xlabel="", ylabel="", width=640, height=400,
               colors=PALETTE, show_grid=True) -> str:
    """Multi-series line chart. Series: (label, ys) or (label, xs, ys)."""
    parsed = _parse_series(series)
    all_x = [x for _, pts in parsed for x, _ in pts]
    all_y = [y for _, pts in parsed for _, y in pts]
    y_ticks = _nice_ticks(min(all_y), max(all_y))
    x_ticks = _nice_ticks(min(all_x), max(all_x))
    c = _Canvas(width, height, title)
    c.open()
    vmin, vmax = y_ticks[0], y_ticks[-1]
    c.axes(y_ticks, [(_fmt(t), c._x(t, x_ticks[0], x_ticks[-1])) for t in x_ticks],
           xlabel, ylabel, grid=show_grid)
    legend_y = c.top + 6
    legend_x = c.right
    for i, (label, pts) in enumerate(parsed):
        color = colors[i % len(colors)]
        points = " ".join(f"{_fmt(c._x(x, x_ticks[0], x_ticks[-1]))},"
                          f"{_fmt(c._y(y, vmin, vmax))}" for x, y in pts)
        c.parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="2.5"><title>{_esc(label)}</title></polyline>')
        for x, y in pts:
            c.parts.append(
                f'<circle cx="{_fmt(c._x(x, x_ticks[0], x_ticks[-1]))}" '
                f'cy="{_fmt(c._y(y, vmin, vmax))}" r="3" fill="{color}"/>')
        c.parts.append(
            f'<rect x="{legend_x - 170}" y="{legend_y}" width="12" height="12" '
            f'fill="{color}"/><text x="{legend_x - 152}" y="{legend_y + 11}" '
            f'font-size="11">{_esc(label)}</text>')
        legend_y += 16
    return c.finish()


def _bar_geometry(c: _Canvas, labels, values, color, xlabel, ylabel,
                  grid, single_color=True):
    vmin = min(0.0, min(values))
    vmax = max(0.0, max(values))
    y_ticks = _nice_ticks(vmin, vmax)
    vmin_t, vmax_t = y_ticks[0], y_ticks[-1]
    slot = (c.right - c.left) / len(values)
    x_labels = [(lab, c.left + slot * (i + 0.5)) for i, lab in enumerate(labels)]
    c.axes(y_ticks, x_labels, xlabel, ylabel, grid=grid)
    base_y = c._y(0.0, vmin_t, vmax_t)
    for i, v in enumerate(values):
        fill = color if single_color else PALETTE[i % len(PALETTE)]
        x = c.left + slot * i + slot * 0.15
        w = slot * 0.7
        y = c._y(v, vmin_t, vmax_t)
        top, h = (y, base_y - y) if v >= 0 else (base_y, y - base_y)
        c.parts.append(
            f'<rect x="{_fmt(x)}" y="{_fmt(top)}" width="{_fmt(w)}" '
            f'height="{_fmt(abs(h))}" fill="{fill}"/>'
            f'<text x="{_fmt(x + w / 2)}" y="{_fmt(top - 4 if v >= 0 else top + abs(h) + 14)}" '
            f'text-anchor="middle" font-size="11">{_esc(_fmt(v))}</text>')


def bar_chart(labels_or_values, values=None, title="", xlabel="", ylabel="",
              color=PALETTE[0], width=640, height=400, show_grid=True) -> str:
    """Bar chart from a {label: value} dict or (labels, values) pair."""
    if isinstance(labels_or_values, dict) and values is None:
        labels = list(labels_or_values.keys())
        vals = [float(v) for v in labels_or_values.values()]
    else:
        labels = list(labels_or_values)
        vals = [float(v) for v in values]
    if len(labels) != len(vals):
        raise ValueError("labels/values length mismatch")
    if not vals:
        raise ValueError("bar chart needs at least one value")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("bar values must be finite")
    c = _Canvas(width, height, title)
    c.open()
    _bar_geometry(c, [str(x) for x in labels], vals, color, xlabel, ylabel, show_grid)
    return c.finish()


def scatter_chart(xs, ys, title="", xlabel="", ylabel="", color=PALETTE[0],
                  width=640, height=400, show_grid=True, radius=4) -> str:
    """Scatter plot of (x, y) points; non-finite points are dropped."""
    if len(xs) != len(ys):
        raise ValueError("xs/ys length mismatch")
    pts = _finite_pairs(xs, ys)
    if not pts:
        raise ValueError("scatter chart needs at least one finite point")
    px = [p[0] for p in pts]
    py = [p[1] for p in pts]
    y_ticks = _nice_ticks(min(py), max(py))
    x_ticks = _nice_ticks(min(px), max(px))
    c = _Canvas(width, height, title)
    c.open()
    c.axes(y_ticks, [(_fmt(t), c._x(t, x_ticks[0], x_ticks[-1])) for t in x_ticks],
           xlabel, ylabel, grid=show_grid)
    for x, y in pts:
        c.parts.append(
            f'<circle cx="{_fmt(c._x(x, x_ticks[0], x_ticks[-1]))}" '
            f'cy="{_fmt(c._y(y, y_ticks[0], y_ticks[-1]))}" r="{radius}" '
            f'fill="{color}" fill-opacity="0.7"/>')
    return c.finish()


def histogram_chart(values, bins=10, title="", xlabel="", ylabel="count",
                    color=PALETTE[0], width=640, height=400, show_grid=True) -> str:
    """Histogram. `bins` is a count or an explicit edge sequence."""
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        raise ValueError("histogram needs at least one finite value")
    lo, hi = min(vals), max(vals)
    if isinstance(bins, int):
        if bins < 1:
            raise ValueError("bins must be >= 1")
        if lo == hi:
            lo -= 0.5
            hi += 0.5
        edges = [lo + (hi - lo) * i / bins for i in range(bins + 1)]
    else:
        edges = [float(e) for e in bins]
        if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("bin edges must be strictly increasing with >= 2 edges")
    counts = [0] * (len(edges) - 1)
    for v in vals:
        for i in range(len(counts)):
            if edges[i] <= v < edges[i + 1] or (i == len(counts) - 1 and v == edges[-1]):
                counts[i] += 1
                break
    labels = [f"{_fmt(edges[i])}–{_fmt(edges[i + 1])}" for i in range(len(counts))]
    c = _Canvas(width, height, title)
    c.open()
    _bar_geometry(c, labels, [float(n) for n in counts], color, xlabel, ylabel, show_grid)
    return c.finish()


def to_html(svg: str, title: str = "Chart") -> str:
    """Wrap an SVG string in a standalone HTML document."""
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="en"><head><meta charset="utf-8">'
        f"<title>{_esc(title)}</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;"
        "color:#111827;background:#f9fafb}</style></head><body>"
        f"<h1>{_esc(title)}</h1>\n{svg}\n</body></html>\n"
    )


def save(content: str, path: Union[str, Path]) -> str:
    """Write SVG/HTML content to disk. Returns the path as a string."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return str(p)
