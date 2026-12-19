"""WHISP-542: ui charts - line/bar/pie/sparkline as std.ui components.

Charts return ``std.ui`` VNode trees (not strings), so they compose
with components and participate in virtual-DOM reconciliation:

>>> from whisper_lang.ui.core import render_html
... render_html(bar_chart({"EU": 10, "US": 20}))
'<svg ...><rect .../>...</svg>'

Geometry reuses the std.plot nice-tick scale; pie slices are true SVG
arc paths (donut variant supported), sparklines are axis-free
polylines.  All inputs validate loudly (empty series, mismatched
lengths, negative pie values, non-finite bars raise ``ValueError``;
non-finite line/sparkline points are dropped pairwise).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

from whisper_lang.stdlib.plot_lib import PALETTE, _nice_ticks
from whisper_lang.ui.core import VNode, h

__all__ = ["line_chart", "bar_chart", "pie_chart", "sparkline"]


def _svg(width, height, title, children):
    return h("svg", {"xmlns": "http://www.w3.org/2000/svg", "width": width,
                     "height": height, "viewBox": f"0 0 {width} {height}",
                     "role": "img"},
             *(([h("title", None, title)] if title else []) + list(children)))


def _finite_pairs(xs, ys):
    return [(float(x), float(y)) for x, y in zip(xs, ys)
            if math.isfinite(float(x)) and math.isfinite(float(y))]


def _scale(vmin, vmax, lo, hi):
    if vmax == vmin:
        mid = (lo + hi) / 2
        return lambda v: mid
    return lambda v: lo + (v - vmin) / (vmax - vmin) * (hi - lo)


# --------------------------------------------------------------------------
# line chart
# --------------------------------------------------------------------------
def line_chart(series, title="", width=640, height=400, colors=PALETTE,
               xlabel="", ylabel="") -> VNode:
    """Series: (label, ys) or (label, xs, ys) tuples."""
    parsed = []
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
        parsed.append((str(label), pts))
    if not parsed:
        raise ValueError("line_chart needs at least one series")

    all_x = [x for _, pts in parsed for x, _ in pts]
    all_y = [y for _, pts in parsed for _, y in pts]
    yt = _nice_ticks(min(all_y), max(all_y))
    xt = _nice_ticks(min(all_x), max(all_x))
    left, right, top, bottom = 60, width - 20, 40, height - 50
    sx = _scale(xt[0], xt[-1], left, right)
    sy = _scale(yt[0], yt[-1], bottom, top)

    kids = []
    for tick in yt:
        y = sy(tick)
        kids.append(h("line", {"x1": left, "y1": y, "x2": right, "y2": y,
                               "stroke": "#e5e7eb"}))
        kids.append(h("text", {"x": left - 8, "y": y + 4, "text-anchor": "end",
                               "font-size": 11}, f"{tick:g}"))
    for tick in xt:
        kids.append(h("text", {"x": sx(tick), "y": bottom + 18,
                               "text-anchor": "middle", "font-size": 11},
                      f"{tick:g}"))
    kids.append(h("line", {"x1": left, "y1": top, "x2": left, "y2": bottom,
                           "stroke": "#9ca3af"}))
    kids.append(h("line", {"x1": left, "y1": bottom, "x2": right, "y2": bottom,
                           "stroke": "#9ca3af"}))
    if xlabel:
        kids.append(h("text", {"x": (left + right) / 2, "y": height - 8,
                               "text-anchor": "middle", "font-size": 12}, xlabel))
    if ylabel:
        cy = (top + bottom) / 2
        kids.append(h("text", {"x": 16, "y": cy, "text-anchor": "middle",
                               "font-size": 12,
                               "transform": f"rotate(-90 16 {cy:g})"}, ylabel))
    ly = top + 6
    for i, (label, pts) in enumerate(parsed):
        color = colors[i % len(colors)]
        points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in pts)
        kids.append(h("polyline", {"points": points, "fill": "none",
                                   "stroke": color, "stroke-width": 2.5},
                      h("title", None, label)))
        for x, y in pts:
            kids.append(h("circle", {"cx": sx(x), "cy": sy(y), "r": 3, "fill": color}))
        kids.append(h("rect", {"x": right - 170, "y": ly, "width": 12, "height": 12,
                               "fill": color}))
        kids.append(h("text", {"x": right - 152, "y": ly + 11, "font-size": 11}, label))
        ly += 16
    return _svg(width, height, title, kids)


# --------------------------------------------------------------------------
# bar chart
# --------------------------------------------------------------------------
def bar_chart(labels_or_values, values=None, title="", width=640, height=400,
              color=PALETTE[0], ylabel="") -> VNode:
    if isinstance(labels_or_values, dict) and values is None:
        labels = [str(k) for k in labels_or_values]
        vals = [float(v) for v in labels_or_values.values()]
    else:
        labels = [str(x) for x in labels_or_values]
        vals = [float(v) for v in values]
    if len(labels) != len(vals):
        raise ValueError("labels/values length mismatch")
    if not vals:
        raise ValueError("bar_chart needs at least one value")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("bar values must be finite")
    ticks = _nice_ticks(min(0.0, min(vals)), max(0.0, max(vals)))
    vmin, vmax = ticks[0], ticks[-1]
    left, right, top, bottom = 60, width - 20, 40, height - 50
    sy = _scale(vmin, vmax, bottom, top)
    kids = []
    for tick in ticks:
        y = sy(tick)
        kids.append(h("line", {"x1": left, "y1": y, "x2": right, "y2": y,
                               "stroke": "#e5e7eb"}))
        kids.append(h("text", {"x": left - 8, "y": y + 4, "text-anchor": "end",
                               "font-size": 11}, f"{tick:g}"))
    slot = (right - left) / len(vals)
    for i, (label, v) in enumerate(zip(labels, vals)):
        x = left + slot * i + slot * 0.15
        w = slot * 0.7
        yv, y0 = sy(v), sy(0.0)
        top_y, height_rect = (yv, y0 - yv) if v >= 0 else (y0, yv - y0)
        kids.append(h("rect", {"x": x, "y": top_y, "width": w,
                               "height": abs(height_rect), "fill": color}))
        kids.append(h("text", {"x": x + w / 2, "y": bottom + 18,
                               "text-anchor": "middle", "font-size": 11}, label))
    kids.append(h("line", {"x1": left, "y1": sy(0.0), "x2": right, "y2": sy(0.0),
                           "stroke": "#9ca3af"}))
    kids.append(h("line", {"x1": left, "y1": top, "x2": left, "y2": bottom,
                           "stroke": "#9ca3af"}))
    if ylabel:
        cy = (top + bottom) / 2
        kids.append(h("text", {"x": 16, "y": cy, "text-anchor": "middle",
                               "font-size": 12,
                               "transform": f"rotate(-90 16 {cy:g})"}, ylabel))
    return _svg(width, height, title, kids)


# --------------------------------------------------------------------------
# sparkline
# --------------------------------------------------------------------------
def sparkline(values, width=120, height=32, color=PALETTE[0],
              stroke_width=2) -> VNode:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if len(vals) < 2:
        raise ValueError("sparkline needs at least two finite values")
    lo, hi = min(vals), max(vals)
    pad = 2
    sx = _scale(0, len(vals) - 1, pad, width - pad)
    sy = _scale(lo, hi, height - pad, pad)
    points = " ".join(f"{sx(i):.2f},{sy(v):.2f}" for i, v in enumerate(vals))
    return _svg(width, height, "", [
        h("polyline", {"points": points, "fill": "none", "stroke": color,
                       "stroke-width": stroke_width}),
    ])


# --------------------------------------------------------------------------
# pie / donut chart
# --------------------------------------------------------------------------
def _polar(cx, cy, r, angle_deg):
    a = math.radians(angle_deg)
    return cx + r * math.cos(a), cy + r * math.sin(a)


def _fmt(v) -> str:
    return f"{v:.2f}"


def pie_chart(data, title="", width=400, height=300, donut=False,
              colors=PALETTE) -> VNode:
    """data: {label: value} dict or (labels, values) pair."""
    if isinstance(data, dict):
        labels = [str(k) for k in data]
        vals = [float(v) for v in data.values()]
    else:
        labels, vals = data
        labels = [str(x) for x in labels]
        vals = [float(v) for v in vals]
    if len(labels) != len(vals):
        raise ValueError("labels/values length mismatch")
    if not vals or any(not math.isfinite(v) for v in vals):
        raise ValueError("pie values must be finite and non-empty")
    if any(v < 0 for v in vals):
        raise ValueError("pie values must be non-negative")
    total = sum(vals)
    if total <= 0:
        raise ValueError("pie values must sum to a positive total")

    cx, cy = width / 2, height / 2
    r = min(width, height) / 2 - 30
    inner = r * 0.55 if donut else 0.0
    kids = []
    angle = -90.0
    nonzero = [(lab, v) for lab, v in zip(labels, vals) if v > 0]
    for i, (label, v) in enumerate(nonzero):
        sweep = 360.0 * v / total
        color = colors[i % len(colors)]
        pct = 100.0 * v / total
        title_text = f"{label}: {v:g} ({pct:.1f}%)"
        if len(nonzero) == 1:
            if donut:
                kids.append(h("circle", {"cx": cx, "cy": cy, "r": (r + inner) / 2,
                                         "fill": "none", "stroke": color,
                                         "stroke-width": r - inner},
                              h("title", None, title_text)))
            else:
                kids.append(h("circle", {"cx": cx, "cy": cy, "r": r, "fill": color},
                              h("title", None, title_text)))
        else:
            x1, y1 = _polar(cx, cy, r, angle)
            x2, y2 = _polar(cx, cy, r, angle + sweep)
            large = 1 if sweep > 180 else 0
            if donut:
                ix1, iy1 = _polar(cx, cy, inner, angle)
                ix2, iy2 = _polar(cx, cy, inner, angle + sweep)
                d = (f"M {_fmt(x1)} {_fmt(y1)} A {_fmt(r)} {_fmt(r)} 0 {large} 1 "
                     f"{_fmt(x2)} {_fmt(y2)} L {_fmt(ix2)} {_fmt(iy2)} "
                     f"A {_fmt(inner)} {_fmt(inner)} 0 {large} 0 {_fmt(ix1)} {_fmt(iy1)} Z")
            else:
                d = (f"M {_fmt(cx)} {_fmt(cy)} L {_fmt(x1)} {_fmt(y1)} "
                     f"A {_fmt(r)} {_fmt(r)} 0 {large} 1 {_fmt(x2)} {_fmt(y2)} Z")
            kids.append(h("path", {"d": d, "fill": color, "stroke": "#ffffff",
                                   "stroke-width": 1},
                          h("title", None, title_text)))
            if pct >= 8.0:
                mid = angle + sweep / 2
                lr = (r + inner) / 2 if donut else r * 0.62
                lx, ly = _polar(cx, cy, lr, mid)
                kids.append(h("text", {"x": lx, "y": ly, "text-anchor": "middle",
                                       "font-size": 11, "fill": "#ffffff"},
                              f"{pct:.0f}%"))
        angle += sweep
    return _svg(width, height, title, kids)
