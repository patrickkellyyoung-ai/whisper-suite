"""WHISP-489: Sidebar navigation & collapsible drawer (`web.sidebar`)."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SidebarItem:
    label: str
    href: str
    active: bool = False


def render_sidebar(
    title: str,
    items: Sequence[SidebarItem],
    collapsed: bool = False,
) -> str:
    cls = "wh-sidebar collapsed" if collapsed else "wh-sidebar"
    nav_items = []
    for item in items:
        active_cls = ' class="active"' if item.active else ""
        nav_items.append(
            f'<li{active_cls}><a href="{html.escape(item.href)}">{html.escape(item.label)}</a></li>'
        )
    return (
        f'<aside class="{cls}" aria-label="{html.escape(title)}">'
        f'<h2>{html.escape(title)}</h2>'
        f'<ul>{"".join(nav_items)}</ul>'
        f"</aside>"
    )
