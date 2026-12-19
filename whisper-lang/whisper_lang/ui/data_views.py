"""WHISP-541: Data display (`ui.table`, `ui.tree`, `ui.badge`, `ui.kpi`, `ui.markdown`)."""

from __future__ import annotations

import html
from typing import Any, Dict, Sequence


def ui_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    ths = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = "".join(f"<td>{html.escape(str(c))}</td>" for c in row)
        trs.append(f"<tr>{tds}</tr>")
    return f'<table class="wh-table"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def ui_tree(node: Dict[str, Any]) -> str:
    label = html.escape(str(node.get("label", "")))
    children = node.get("children", [])
    if not children:
        return f"<li>{label}</li>"
    sub = "".join(ui_tree(ch) for ch in children)
    return f"<li><details open><summary>{label}</summary><ul>{sub}</ul></details></li>"


def ui_badge(text: str, tone: str = "neutral") -> str:
    return f'<span class="wh-badge wh-badge-{html.escape(tone)}">{html.escape(text)}</span>'


def ui_kpi(label: str, value: Any, delta: str = "") -> str:
    delta_html = f'<span class="wh-kpi-delta">{html.escape(delta)}</span>' if delta else ""
    return (
        f'<div class="wh-kpi"><div class="wh-kpi-label">{html.escape(label)}</div>'
        f'<div class="wh-kpi-value">{html.escape(str(value))}</div>{delta_html}</div>'
    )


def ui_markdown(text: str) -> str:
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("# "):
            lines.append(f"<h1>{html.escape(s[2:])}</h1>")
        elif s.startswith("## "):
            lines.append(f"<h2>{html.escape(s[3:])}</h2>")
        elif s:
            lines.append(f"<p>{html.escape(s)}</p>")
    return f'<div class="wh-markdown">{"".join(lines)}</div>'
