"""WHISP-553: Accessibility audit for `std.ui` (ARIA roles, focus rings, keyboard nav).

Audits a ``std.ui`` VNode tree (or rendered HTML) for accessibility issues:

* **Interactive elements** (button, a[href], input, select, textarea, [role=button])
  must be keyboard-focusable and have an accessible name (text content, ``aria-label``,
  ``aria-labelledby``, or a linked ``<label>``).
* **Images** (img, [role=img]) must have ``alt`` or ``aria-label``.
* **Form controls** must have an associated label (``<label for>``, wrapping label,
  ``aria-label``, ``aria-labelledby``, or ``title``).
* **Focus rings** must not be removed: ``outline: none`` / ``outline: 0`` on a
  focusable element without a compensating ``:focus-visible`` style is flagged.
* **ARIA roles** must be valid and not misused (e.g. ``role="button"`` on a
  non-interactive element without a keyboard handler).
* **Keyboard navigation**: interactive elements should be reachable (no negative
  ``tabindex`` on primary controls) and ``tabindex`` values should be sensible.

Each issue is an :class:`AccessibilityIssue` with a severity (``error``/``warning``),
a stable ``code``, the element path, and a human message. :func:`audit` walks a VNode
tree; :func:`audit_html` parses rendered HTML with the stdlib HTML parser and audits
the resulting elements. :func:`summary` returns a compact report.

Runs with the stdlib only:

    python whisper_lang/ui/a11y.py
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

# make the project root importable regardless of cwd (runner sets cwd to module dir)
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.ui.core import VNode, h, render_html

__all__ = [
    "AccessibilityIssue", "audit", "audit_html", "summary",
    "INTERACTIVE_TAGS", "VOID_IMAGE_TAGS", "VALID_ARIA_ROLES",
]

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------
INTERACTIVE_TAGS = frozenset({
    "button", "a", "input", "select", "textarea", "summary", "details",
    "audio", "video", "iframe", "object",
})

# elements that are interactive only when they carry a role or handler
ROLE_INTERACTIVE = frozenset({"button", "link", "checkbox", "radio", "switch",
                              "tab", "menuitem", "option", "slider", "spinbutton",
                              "textbox", "combobox", "searchbox", "listbox",
                              "treeitem", "gridcell", "menuitemcheckbox",
                              "menuitemradio", "button"})

FORM_CONTROL_TAGS = frozenset({"input", "select", "textarea", "button"})

VOID_IMAGE_TAGS = frozenset({"img", "area", "canvas", "svg", "object", "embed"})

VALID_ARIA_ROLES = frozenset({
    "alert", "alertdialog", "application", "article", "banner", "button",
    "cell", "checkbox", "columnheader", "combobox", "complementary",
    "contentinfo", "definition", "dialog", "directory", "document",
    "feed", "figure", "form", "grid", "gridcell", "group", "heading",
    "img", "link", "list", "listbox", "listitem", "log", "main", "marquee",
    "math", "menu", "menubar", "menuitem", "menuitemcheckbox",
    "menuitemradio", "navigation", "none", "note", "option", "presentation",
    "progressbar", "radio", "radiogroup", "region", "row", "rowgroup",
    "rowheader", "scrollbar", "search", "searchbox", "separator", "slider",
    "spinbutton", "status", "switch", "tab", "table", "tablist", "tabpanel",
    "term", "textbox", "timer", "toolbar", "tooltip", "tree", "treegrid",
    "treeitem", "banner", "complementary", "contentinfo", "main",
    "navigation", "region", "search",
})

# focusable by default
NATURALLY_FOCUSABLE = frozenset({"a", "button", "input", "select", "textarea",
                                 "summary", "iframe", "audio", "video", "object"})

# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AccessibilityIssue:
    severity: str            # "error" | "warning"
    code: str                # stable machine code, e.g. "missing-accessible-name"
    path: Tuple[Any, ...]    # child-index path from the root
    message: str

    def as_dict(self) -> dict:
        return {"severity": self.severity, "code": self.code,
                "path": list(self.path), "message": self.message}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _text_of(node: Any) -> str:
    """Collect the visible text of a node (recursively)."""
    if isinstance(node, str):
        return node
    if not isinstance(node, VNode):
        return str(node)
    return "".join(_text_of(c) for c in node.children)


def _has_accessible_name(props: dict, node: VNode, labelled_ids: set) -> bool:
    if props.get("aria-label"):
        return True
    if props.get("aria-labelledby"):
        return True
    if props.get("title"):
        return True
    if props.get("alt"):
        return True
    if props.get("id") and props.get("id") in labelled_ids:
        return True
    if _text_of(node).strip():
        return True
    return False


def _is_focusable(props: dict, tag: str) -> bool:
    if tag in NATURALLY_FOCUSABLE:
        return True
    if props.get("tabindex") is not None:
        try:
            return int(props.get("tabindex")) >= 0
        except (TypeError, ValueError):
            return True
    return False


def _focus_ring_removed(props: dict) -> bool:
    style = props.get("style")
    if isinstance(style, dict):
        outline = str(style.get("outline", "")).strip().lower()
    elif isinstance(style, str):
        outline = ""
        for part in style.split(";"):
            k, _, v = part.partition(":")
            if k.strip().lower() == "outline":
                outline = v.strip().lower()
                break
    else:
        outline = ""
    if outline in ("none", "0", "0px", "0 solid", "none !important"):
        return True
    return False


def _has_focus_visible_compensation(props: dict) -> bool:
    # a :focus-visible style key or a focus-visible class is acceptable
    if props.get("focus-visible") or props.get("focusVisible"):
        return True
    cls = str(props.get("className") or props.get("class") or "")
    return "focus-visible" in cls or "focus-visible" in str(props.get("style") or "")


# --------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------
def _audit_node(node: Any, path: Tuple[Any, ...], issues: List[AccessibilityIssue],
                labelled_ids: set) -> None:
    if not isinstance(node, VNode):
        return
    tag = node.tag
    if not isinstance(tag, str):
        # function component: resolve and audit its output
        from whisper_lang.ui.core import _resolve
        resolved = _resolve(node)
        if isinstance(resolved, VNode):
            _audit_node(resolved, path, issues, labelled_ids)
        return

    props = node.props
    role = props.get("role")
    is_interactive = tag in INTERACTIVE_TAGS or (role in ROLE_INTERACTIVE)

    # collect label associations: <label for="x"> or <label htmlFor="x">
    if tag == "label":
        for key in ("for", "htmlFor"):
            target = props.get(key)
            if target:
                labelled_ids.add(str(target))

    # 1. valid ARIA role
    if role is not None and str(role) not in VALID_ARIA_ROLES:
        issues.append(AccessibilityIssue(
            "error", "invalid-aria-role", path,
            f"unknown ARIA role {role!r} on <{tag}>"))

    # 2. interactive elements need an accessible name
    if is_interactive and not _has_accessible_name(props, node, labelled_ids):
        issues.append(AccessibilityIssue(
            "error", "missing-accessible-name", path,
            f"interactive <{tag}> has no accessible name (add aria-label, text, or a label)"))

    # 3. images need alt / aria-label
    if tag in VOID_IMAGE_TAGS and not _has_accessible_name(props, node, labelled_ids):
        issues.append(AccessibilityIssue(
            "error", "missing-image-alt", path,
            f"image <{tag}> has no alt text or aria-label"))

    # 4. form controls need a label
    if tag in FORM_CONTROL_TAGS and not _has_accessible_name(props, node, labelled_ids):
        issues.append(AccessibilityIssue(
            "error", "missing-form-label", path,
            f"form control <{tag}> has no associated label"))

    # 5. focus ring must not be removed without compensation
    if is_interactive and _focus_ring_removed(props) and not _has_focus_visible_compensation(props):
        issues.append(AccessibilityIssue(
            "warning", "focus-ring-removed", path,
            f"focus ring removed on <{tag}> without a :focus-visible style"))

    # 6. keyboard reachability
    if is_interactive and not _is_focusable(props, tag):
        issues.append(AccessibilityIssue(
            "warning", "not-keyboard-focusable", path,
            f"interactive <{tag}> is not keyboard-focusable (negative tabindex)"))

    # 7. role="button" on a non-interactive element needs a keyboard handler
    if role == "button" and tag not in INTERACTIVE_TAGS:
        has_handler = any(k for k in props if k.startswith("on_") or k.startswith("on"))
        if not has_handler:
            issues.append(AccessibilityIssue(
                "warning", "role-button-no-handler", path,
                f"<{tag}> has role=\"button\" but no keyboard/click handler"))

    # recurse
    for i, child in enumerate(node.children):
        _audit_node(child, path + (i,), issues, labelled_ids)


def audit(tree: Any) -> List[AccessibilityIssue]:
    """Audit a VNode tree; returns a list of AccessibilityIssue (empty = clean)."""
    issues: List[AccessibilityIssue] = []
    _audit_node(tree, (), issues, set())
    return issues


def audit_html(html: str) -> List[AccessibilityIssue]:
    """Audit rendered HTML by parsing it into a VNode-like tree.

    Uses the stdlib HTML parser (html.parser) to build a lightweight element
    tree, then audits it with the same rules.
    """
    from html.parser import HTMLParser

    class _MNode:
        __slots__ = ("tag", "props", "children")

        def __init__(self, tag, props):
            self.tag = tag
            self.props = props
            self.children = []

        def to_vnode(self):
            return VNode(self.tag, dict(self.props),
                         tuple(c.to_vnode() if isinstance(c, _MNode) else c
                               for c in self.children))

    class _Builder(HTMLParser):
        def __init__(self):
            super().__init__()
            self.stack: list = []
            self.roots: list = []

        def _add(self, tag, attrs):
            node = _MNode(tag, {k: v for k, v in attrs})
            if self.stack:
                self.stack[-1].children.append(node)
            else:
                self.roots.append(node)
            self.stack.append(node)

        def handle_starttag(self, tag, attrs):
            self._add(tag, attrs)

        def handle_startendtag(self, tag, attrs):
            node = _MNode(tag, {k: v for k, v in attrs})
            if self.stack:
                self.stack[-1].children.append(node)
            else:
                self.roots.append(node)

        def handle_endtag(self, tag):
            if self.stack:
                self.stack.pop()

        def handle_data(self, data):
            if self.stack:
                self.stack[-1].children.append(data)

    builder = _Builder()
    builder.feed(html)
    issues: List[AccessibilityIssue] = []
    labelled: set = set()
    for root in builder.roots:
        _audit_node(root.to_vnode(), (), issues, labelled)
    return issues


def summary(issues: Iterable[AccessibilityIssue]) -> str:
    """Compact human-readable report."""
    issues = list(issues)
    if not issues:
        return "a11y: PASS (0 issues)"
    lines = [f"a11y: {len(issues)} issue(s)"]
    for it in issues:
        lines.append(f"  [{it.severity}] {it.code} @ {list(it.path)}: {it.message}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    # a clean tree: button with label, labelled input, alt image, focus-visible
    clean = (
        h("div", {"className": "app"},
          h("button", {"aria-label": "Save"}, "Save"),
          h("label", {"htmlFor": "name"}, "Name"),
          h("input", {"id": "name", "type": "text"}),
          h("img", {"src": "x.png", "alt": "logo"}),
          h("a", {"href": "/home", "className": "focus-visible"}, "Home")))
    clean_issues = audit(clean)
    assert not clean_issues, summary(clean_issues)

    # a tree with problems
    bad = (
        h("div", None,
          h("button", {"style": {"outline": "none"}}, ""),          # no name + ring removed
          h("img", {"src": "y.png"}),                                # no alt
          h("input", {"type": "text"}),                              # no label
          h("div", {"role": "button"}),                              # role button, no handler
          h("span", {"role": "bogus-role"})))                        # invalid role
    bad_issues = audit(bad)
    codes = {i.code for i in bad_issues}
    assert "missing-accessible-name" in codes
    assert "missing-image-alt" in codes
    assert "missing-form-label" in codes
    assert "role-button-no-handler" in codes
    assert "invalid-aria-role" in codes
    assert "focus-ring-removed" in codes

    print(summary(clean_issues))
    print(summary(bad_issues))
    print("WHISP553_A11Y_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())