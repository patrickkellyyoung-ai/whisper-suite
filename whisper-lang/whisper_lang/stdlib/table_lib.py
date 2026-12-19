"""WHISP-315: std.table — ASCII/Unicode pretty tables & progress bars.

Aligned terminal tables in three styles (``ascii``, ``unicode`` box
drawing, ``markdown`` pipes), per-column alignment (auto: numeric
right-aligns), multiline cells, and ``max_width`` truncation with
ellipses. Plus ``progress_bar`` (clamped 0..1 fraction, percent/label)
and ``sparkline`` for in-line trend rendering. Widths are display
widths: East-Asian wide characters count as 2 so columns stay aligned
with CJK text.
"""
from __future__ import annotations

import math
import unicodedata

_STYLES = ("ascii", "unicode", "markdown")
_BLOCKS = "▁▂▃▄▅▆▇█"


class TableError(ValueError):
    pass


def display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _pad(text: str, width: int, align: str) -> str:
    pad = width - display_width(text)
    if pad <= 0:
        return text
    if align == "right":
        return " " * pad + text
    if align == "center":
        left = pad // 2
        return " " * left + text + " " * (pad - left)
    return text + " " * pad


def _truncate(text: str, width: int) -> str:
    if display_width(text) <= width:
        return text
    if width < 2:
        return "…"
    out, used = [], 0
    for ch in text:
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if used + w > width - 1:
            break
        out.append(ch)
        used += w
    return "".join(out) + "…"


def _is_number(text: str) -> bool:
    try:
        float(text.replace(",", ""))
        return True
    except ValueError:
        return False


def render_table(headers, rows, aligns=None, style: str = "unicode",
                 title: str | None = None, max_width: int | None = None) -> str:
    if style not in _STYLES:
        raise TableError(f"unknown table style {style!r}; expected one of {_STYLES}")
    headers = [str(h) for h in headers]
    if not headers:
        raise TableError("a table needs at least one column")
    ncols = len(headers)
    body = []
    for row in rows:
        cells = [str(c) for c in row]
        if len(cells) != ncols:
            raise TableError(f"row has {len(cells)} cells, expected {ncols}: {row!r}")
        body.append(cells)
    if aligns is None:
        aligns = []
        for col in range(ncols):
            numeric = bool(body) and all(_is_number(r[col].splitlines()[0])
                                          for r in body if r[col] != "")
            aligns.append("right" if numeric else "left")
    if len(aligns) != ncols or any(a not in ("left", "right", "center") for a in aligns):
        raise TableError(f"aligns must be {ncols} of left/right/center, got {aligns!r}")

    widths = [display_width(h) for h in headers]
    split_body = []
    for row in body:
        split = [c.split("\n") for c in row]
        split_body.append(split)
        for col, cell_lines in enumerate(split):
            widths[col] = max(widths[col], *(display_width(l) for l in cell_lines))

    if max_width is not None:
        frame = 4 * ncols + 1 if style != "markdown" else 3 * ncols + 1
        total = sum(widths) + frame
        while total > max_width and max(widths) > 3:
            widest = widths.index(max(widths))
            widths[widest] -= 1
            total -= 1

    def cell_lines(cell: str, width: int) -> list[str]:
        return [_truncate(l, width) for l in cell.split("\n")]

    def joinedRow(cells: list[str], line_idx: int, sep: str, edge: str) -> str:
        parts = []
        for col, cell in enumerate(cells):
            lines = cell_lines(cell, widths[col]) if col < len(cells) else [""]
            text = lines[line_idx] if line_idx < len(lines) else ""
            parts.append(" " + _pad(text, widths[col], aligns[col]) + " ")
        return edge + sep.join(parts) + edge

    lines: list[str] = []
    if title:
        lines.append(str(title))
    if style == "markdown":
        lines.append("| " + " | ".join(_pad(_truncate(h, widths[i]), widths[i], aligns[i])
                                        for i, h in enumerate(headers)) + " |")
        marks = {"left": ":---", "right": "---:", "center": ":---:"}
        lines.append("| " + " | ".join(marks[a].ljust(widths[i], "-") if a != "center"
                                       else ":" + "-" * max(1, widths[i] - 2) + ":"
                                       for i, a in enumerate(aligns)) + " |")
        for row in body:
            for li in range(max(len(c.split("\n")) for c in row)):
                lines.append(joinedRow(row, li, "|", "|"))
        return "\n".join(lines)

    if style == "ascii":
        hbar, vbar, corners = "-", "|", ("+", "+", "+", "+")
    else:
        hbar, vbar, corners = "─", "│", ("┌", "┬", "┐", "┘")
        corners = ("┌", "┬", "┐", "┘")
    tl, tm, tr, _br = corners

    def border(left, mid, right):
        return left + mid.join(hbar * (w + 2) for w in widths) + right

    edge = "|" if style == "ascii" else "│"
    lines.append(border(tl, "+" if style == "ascii" else "┬", tr))
    lines.append(joinedRow(headers, 0, edge, edge))
    lines.append(border("+" if style == "ascii" else "├",
                         "+" if style == "ascii" else "┼",
                         "+" if style == "ascii" else "┤"))
    for row in body:
        height = max(len(c.split("\n")) for c in row)
        for li in range(height):
            lines.append(joinedRow(row, li, edge, edge))
    lines.append(border("+" if style == "ascii" else "└",
                         "+" if style == "ascii" else "┴",
                         "+" if style == "ascii" else "┘"))
    return "\n".join(lines)


def progress_bar(fraction: float, width: int = 40, style: str = "unicode",
                 label: str = "", show_percent: bool = True) -> str:
    if style not in ("ascii", "unicode"):
        raise TableError(f"unknown bar style {style!r}; expected ascii or unicode")
    if not isinstance(width, int) or width <= 0:
        raise TableError(f"width must be a positive int, got {width!r}")
    try:
        frac = float(fraction)
    except (TypeError, ValueError):
        raise TableError(f"fraction must be a number, got {fraction!r}") from None
    if math.isnan(frac):
        raise TableError("fraction must not be NaN")
    frac = min(1.0, max(0.0, frac))
    filled = int(round(frac * width))
    if style == "unicode":
        bar = "█" * filled + "░" * (width - filled)
    else:
        bar = "#" * filled + "-" * (width - filled)
    parts = [f"[{bar}]"]
    if label:
        parts.append(str(label))
    if show_percent:
        parts.append(f"{frac * 100:.1f}%".rstrip("0").rstrip(".") + "%"
                     if float(f"{frac * 100:.1f}") != int(frac * 100) else f"{int(frac * 100)}%")
    return " ".join(parts)


def sparkline(values, min_value: float | None = None,
              max_value: float | None = None) -> str:
    vals = []
    for v in values:
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            raise TableError(f"sparkline values must be numbers, got {v!r}") from None
    if not vals:
        raise TableError("sparkline needs at least one value")
    lo = min(vals) if min_value is None else float(min_value)
    hi = max(vals) if max_value is None else float(max_value)
    if hi < lo:
        raise TableError(f"max_value {hi} < min_value {lo}")
    if hi == lo:
        return _BLOCKS[(len(_BLOCKS) - 1) // 2] * len(vals)
    out = []
    for v in vals:
        scaled = (v - lo) / (hi - lo)
        scaled = min(1.0, max(0.0, scaled))
        out.append(_BLOCKS[min(len(_BLOCKS) - 1, int(scaled * len(_BLOCKS)))])
    return "".join(out)
