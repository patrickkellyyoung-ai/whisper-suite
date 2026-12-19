"""WHISP-539: std.ui layout primitives - col, row, grid, card, split.

Flex/grid layout components returning ``std.ui`` VNodes with inline
styles, so they compose with the reconciler like any other element:

>>> render_html(col(h("p", None, "a"), h("p", None, "b"), gap=12))
'<div style="display: flex; flex-direction: column; gap: 12px">...'
>>> card("Title", h("p", None, "body"), footer=h("small", None, "foot"))

Alignment keywords follow CSS flexbox (``align`` = align-items,
``justify`` = justify-content) and are validated.  ``gap`` accepts an
int (pixels) or a CSS length string.  Extra props (``id``,
``className``, ...) pass through, merging ``className`` and letting a
user ``style`` dict override individual layout keys.
"""
from __future__ import annotations

from typing import Optional

from whisper_lang.ui.core import VNode, h

__all__ = ["col", "row", "grid", "card", "split", "spacer", "center"]

_ALIGN = ("stretch", "flex-start", "center", "flex-end", "baseline")
_JUSTIFY = ("flex-start", "center", "flex-end", "space-between",
            "space-around", "space-evenly")


def _gap_px(gap) -> str:
    if isinstance(gap, bool):
        raise ValueError(f"gap must be a number or CSS length, got {gap!r}")
    if isinstance(gap, (int, float)):
        return f"{gap:g}px"
    return str(gap)


def _merge_props(base_style: dict, props: dict, extra_class: str = "") -> dict:
    props = dict(props or {})
    style = dict(base_style)
    user_style = props.pop("style", None)
    if isinstance(user_style, dict):
        style.update(user_style)
    elif user_style:
        style["raw"] = user_style  # core renderer serializes dicts only; keep simple
        style.pop("raw")
        props["style"] = user_style
        return props
    if style:
        props["style"] = style
    classes = [c for c in (props.get("className", ""), extra_class) if c]
    if classes:
        props["className"] = " ".join(classes)
    return props


def _check_align_justify(align, justify):
    if align not in _ALIGN:
        raise ValueError(f"align must be one of {_ALIGN}, got {align!r}")
    if justify not in _JUSTIFY:
        raise ValueError(f"justify must be one of {_JUSTIFY}, got {justify!r}")


def col(*children, gap=8, align="stretch", justify="flex-start", **props) -> VNode:
    """Vertical flex column."""
    _check_align_justify(align, justify)
    style = {"display": "flex", "flex-direction": "column",
             "gap": _gap_px(gap), "align-items": align,
             "justify-content": justify}
    return h("div", _merge_props(style, props, "ui-col"), *children)


def row(*children, gap=8, align="center", justify="flex-start",
        wrap=False, **props) -> VNode:
    """Horizontal flex row."""
    _check_align_justify(align, justify)
    style = {"display": "flex", "flex-direction": "row",
             "gap": _gap_px(gap), "align-items": align,
             "justify-content": justify}
    if wrap:
        style["flex-wrap"] = "wrap"
    return h("div", _merge_props(style, props, "ui-row"), *children)


def grid(*children, columns=2, gap=8, row_gap=None, **props) -> VNode:
    """CSS grid; `columns` is an int count or a template string."""
    if isinstance(columns, bool):
        raise ValueError(f"columns must be an int count or template string, got {columns!r}")
    if isinstance(columns, int):
        if columns < 1:
            raise ValueError(f"columns must be >= 1, got {columns}")
        template = f"repeat({columns}, 1fr)"
    else:
        template = str(columns)
        if not template.strip():
            raise ValueError("grid template must not be empty")
    style = {"display": "grid", "grid-template-columns": template,
             "gap": _gap_px(gap)}
    if row_gap is not None:
        style["row-gap"] = _gap_px(row_gap)
    return h("div", _merge_props(style, props, "ui-grid"), *children)


def card(*children, title=None, subtitle=None, footer=None, elevation=1,
         **props) -> VNode:
    """Bordered card surface with optional header/footer sections."""
    if elevation not in (0, 1, 2, 3):
        raise ValueError(f"elevation must be 0, 1, 2 or 3, got {elevation!r}")
    shadows = {0: "none",
               1: "0 1px 3px rgba(0,0,0,0.12)",
               2: "0 4px 12px rgba(0,0,0,0.16)",
               3: "0 10px 28px rgba(0,0,0,0.22)"}
    style = {"background": "#ffffff", "border": "1px solid #e5e7eb",
             "border-radius": "10px", "padding": "16px",
             "box-shadow": shadows[elevation]}
    sections = []
    if title is not None or subtitle is not None:
        header = []
        if title is not None:
            header.append(h("div", {"className": "card-title",
                                    "style": {"font-size": "16px",
                                              "font-weight": "600"}}, title))
        if subtitle is not None:
            header.append(h("div", {"className": "card-subtitle",
                                    "style": {"font-size": "13px",
                                              "color": "#6b7280"}}, subtitle))
        sections.append(h("div", {"className": "card-header"}, *header))
    sections.append(h("div", {"className": "card-body"}, *children))
    if footer is not None:
        sections.append(h("div", {"className": "card-footer"}, footer))
    return h("div", _merge_props(style, props, "ui-card"), *sections)


def split(a, b, ratio=(1, 1), orientation="horizontal", gap=8, **props) -> VNode:
    """Two-pane split with proportional flex-grow panes."""
    if orientation not in ("horizontal", "vertical"):
        raise ValueError(
            f"orientation must be horizontal|vertical, got {orientation!r}")
    try:
        r1, r2 = ratio
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ratio must be a (left, right) pair, got {ratio!r}") from exc
    if not (isinstance(r1, (int, float)) and isinstance(r2, (int, float))
            and not isinstance(r1, bool) and not isinstance(r2, bool)
            and r1 > 0 and r2 > 0):
        raise ValueError(f"ratio values must be positive numbers, got {ratio!r}")
    direction = "row" if orientation == "horizontal" else "column"
    style = {"display": "flex", "flex-direction": direction, "gap": _gap_px(gap)}
    panes = []
    for child, grow in ((a, r1), (b, r2)):
        panes.append(h("div", {"className": "split-pane",
                               "style": {"flex-grow": str(grow), "flex-basis": "0"}}, child))
    return h("div", _merge_props(style, props, "ui-split"), *panes)


def spacer(size=8) -> VNode:
    """Fixed-size empty spacer (height in a column, width in a row:
    both dimensions set so it works in either parent)."""
    length = _gap_px(size)
    if isinstance(size, str) and not any(ch.isdigit() for ch in size):
        raise ValueError(f"spacer size must be numeric or a CSS length, got {size!r}")
    return h("div", {"className": "ui-spacer", "aria-hidden": "true",
                     "style": {"flex": "none", "width": length, "height": length}})


def center(child, **props) -> VNode:
    """Center a single child both axes via flex."""
    style = {"display": "flex", "align-items": "center",
             "justify-content": "center"}
    return h("div", _merge_props(style, props, "ui-center"), child)
