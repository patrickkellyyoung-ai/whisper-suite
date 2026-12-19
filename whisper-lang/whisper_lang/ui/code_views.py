"""WHISP-550: ui.diff_view & ui.code_view - diff and code viewer components.

``diff_view(old, new)`` renders a unified diff (difflib opcodes grouped
with configurable context) as a ``std.ui`` table with old/new line
numbers, ``+``/``-`` signs, and per-kind row classes.
``code_view(code, ...)`` renders source with line numbers and
optional line highlighting.  Both return VNodes, so they compose with
components and reconcile normally:

>>> tree = diff_view("a\\nb\\n", "a\\nB\\n")
... render_html(tree)   # doctest-lite: a table with one del + one add row

Highlighting is structural only (line numbers/classes) - there is no
syntax-highlighting tokenizer; code is escaped verbatim.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Iterable, Optional

from whisper_lang.ui.core import VNode, h

__all__ = ["DiffLine", "compute_diff", "diff_stats", "diff_view", "code_view"]


@dataclass(frozen=True)
class DiffLine:
    kind: str                 # "context" | "add" | "del"
    text: str
    old_no: Optional[int]     # 1-based, None for additions
    new_no: Optional[int]     # 1-based, None for deletions


def compute_diff(old: str, new: str, context: int = 3) -> list:
    """Unified-diff lines between two texts (difflib SequenceMatcher)."""
    if context < 0:
        raise ValueError(f"context must be >= 0, got {context}")
    old_lines = (old or "").splitlines()
    new_lines = (new or "").splitlines()
    if old_lines == new_lines:
        # difflib suppresses all-equal groups; a viewer wants the lines.
        return [DiffLine("context", text, i + 1, i + 1)
                for i, text in enumerate(old_lines)]
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    out: list = []
    for group in matcher.get_grouped_opcodes(context):
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for k in range(i2 - i1):
                    out.append(DiffLine("context", old_lines[i1 + k],
                                        i1 + k + 1, j1 + k + 1))
            else:
                for k in range(i1, i2):
                    out.append(DiffLine("del", old_lines[k], k + 1, None))
                for k in range(j1, j2):
                    out.append(DiffLine("add", new_lines[k], None, k + 1))
    return out


def diff_stats(old: str, new: str) -> dict:
    """Added/removed line counts over the FULL diff (no context trim)."""
    counts = {"added": 0, "removed": 0, "context": 0}
    old_lines = (old or "").splitlines()
    new_lines = (new or "").splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            counts["removed"] += i2 - i1
        if tag in ("insert", "replace"):
            counts["added"] += j2 - j1
        if tag == "equal":
            counts["context"] += i2 - i1
    return counts


def diff_view(old: str, new: str, title_old: str = "Before",
              title_new: str = "After", context: int = 3,
              show_titles: bool = True) -> VNode:
    """Unified diff table component."""
    lines = compute_diff(old, new, context=context)
    if not lines:
        if (old or "") == (new or "") and old:
            return h("div", {"className": "diff-view diff-empty"},
                     h("p", None, "No differences"))
        return h("div", {"className": "diff-view diff-empty"},
                 h("p", None, "No differences"))
    rows = []
    if show_titles:
        rows.append(h("thead", None,
                      h("tr", None,
                        h("th", {"className": "diff-old"}, title_old),
                        h("th", {"className": "diff-new"}, title_new),
                        h("th", {"className": "diff-code"}, ""))))
    body_rows = []
    for line in lines:
        sign = {"add": "+", "del": "-", "context": " "}[line.kind]
        body_rows.append(h(
            "tr", {"className": f"diff-{line.kind}"},
            h("td", {"className": "diff-lineno"}, "" if line.old_no is None else str(line.old_no)),
            h("td", {"className": "diff-lineno"}, "" if line.new_no is None else str(line.new_no)),
            h("td", {"className": "diff-sign"}, sign),
            h("td", {"className": "diff-code"}, line.text)))
    rows.append(h("tbody", None, *body_rows))
    return h("table", {"className": "diff-view"}, *rows)


def code_view(code: str, language: str = "", title: str = "",
              line_numbers: bool = True, start_line: int = 1,
              highlight_lines: Iterable[int] = ()) -> VNode:
    """Source viewer: pre/code with per-line spans and optional numbers."""
    highlighted = set(highlight_lines)
    lines = (code or "").splitlines() or [""]
    line_nodes = []
    for offset, text in enumerate(lines):
        no = start_line + offset
        cls = "code-line hl" if no in highlighted else "code-line"
        kids = []
        if line_numbers:
            kids.append(h("span", {"className": "code-lineno"}, str(no)))
        kids.append(h("span", {"className": "code-text"}, text if text else " "))
        line_nodes.append(h("span", {"className": cls}, *kids))
    attrs = {"className": "code-view"}
    if language:
        attrs["data-language"] = language
    children = []
    if title:
        children.append(h("div", {"className": "code-title"}, title))
    children.append(h("pre", None, h("code", None, *line_nodes)))
    return h("div", attrs, *children)
