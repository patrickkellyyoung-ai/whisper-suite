"""Declarative page layout (`web.title`, `web.markdown`, `web.columns`, `web.tabs`) for Whisper v0.4."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class LayoutNode:
    """A single node in a declarative Whisper web page layout."""

    kind: str
    props: Dict[str, Any] = field(default_factory=dict)
    children: List["LayoutNode"] = field(default_factory=list)

    def add(self, child: "LayoutNode") -> "LayoutNode":
        self.children.append(child)
        return child

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "props": dict(self.props),
            "children": [c.to_dict() for c in self.children],
        }

    def render_html(self) -> str:
        if self.kind == "title":
            text = html.escape(str(self.props.get("text", "")))
            level = int(self.props.get("level", 1))
            level = max(1, min(6, level))
            return f"<h{level} class=\"wh-title\">{text}</h{level}>"

        if self.kind == "markdown":
            raw = str(self.props.get("text", ""))
            lines = []
            for line in raw.splitlines():
                s = line.strip()
                if s.startswith("### "):
                    lines.append(f"<h3>{html.escape(s[4:])}</h3>")
                elif s.startswith("## "):
                    lines.append(f"<h2>{html.escape(s[3:])}</h2>")
                elif s.startswith("# "):
                    lines.append(f"<h1>{html.escape(s[2:])}</h1>")
                elif s:
                    lines.append(f"<p>{html.escape(s)}</p>")
            return f"<div class=\"wh-markdown\">{''.join(lines)}</div>"

        if self.kind == "columns":
            inner = "".join(c.render_html() for c in self.children)
            return f"<div class=\"wh-columns\" data-count=\"{len(self.children)}\">{inner}</div>"

        if self.kind == "column":
            inner = "".join(c.render_html() for c in self.children)
            return f"<div class=\"wh-column\">{inner}</div>"

        if self.kind == "tabs":
            inner = "".join(c.render_html() for c in self.children)
            return f"<div class=\"wh-tabs\">{inner}</div>"

        if self.kind == "tab":
            label = html.escape(str(self.props.get("label", "")))
            inner = "".join(c.render_html() for c in self.children)
            return f"<section class=\"wh-tab\" data-label=\"{label}\">{inner}</section>"

        inner = "".join(c.render_html() for c in self.children)
        return f"<div class=\"wh-{html.escape(self.kind)}\">{inner}</div>"


class PageLayout:
    """Declarative page builder supporting title, markdown, columns, and tabs."""

    def __init__(self, page_title: str = "Whisper App") -> None:
        self.root = LayoutNode(kind="page", props={"title": page_title})

    def title(self, text: str, level: int = 1) -> LayoutNode:
        return self.root.add(title(text, level=level))

    def markdown(self, text: str) -> LayoutNode:
        return self.root.add(markdown(text))

    def columns(self, count: int) -> List[LayoutNode]:
        node = columns(count)
        self.root.add(node)
        return list(node.children)

    def tabs(self, labels: Sequence[str]) -> List[LayoutNode]:
        node = tabs(labels)
        self.root.add(node)
        return list(node.children)

    def to_tree(self) -> Dict[str, Any]:
        return self.root.to_dict()

    def render_html(self) -> str:
        body = "".join(c.render_html() for c in self.root.children)
        t = html.escape(str(self.root.props.get("title", "Whisper App")))
        return f"<!doctype html><html><head><title>{t}</title></head><body>{body}</body></html>"


def title(text: str, level: int = 1) -> LayoutNode:
    return LayoutNode(kind="title", props={"text": text, "level": level})


def markdown(text: str) -> LayoutNode:
    return LayoutNode(kind="markdown", props={"text": text})


def columns(count: int) -> LayoutNode:
    if count <= 0:
        raise ValueError("columns count must be >= 1")
    return LayoutNode(
        kind="columns",
        props={"count": count},
        children=[LayoutNode(kind="column", props={"index": i}) for i in range(count)],
    )


def tabs(labels: Sequence[str]) -> LayoutNode:
    if not labels:
        raise ValueError("tabs requires at least one label")
    return LayoutNode(
        kind="tabs",
        props={"labels": list(labels)},
        children=[LayoutNode(kind="tab", props={"label": lbl, "index": i}) for i, lbl in enumerate(labels)],
    )
