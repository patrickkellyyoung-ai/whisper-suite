"""WHISP-558: ``ui.test_render`` - component unit-test harness, no browser.

Renders std.ui trees in-process (components fully resolved) and offers
assertions tuned for components: selector finds, text/HTML checks,
attribute reads, and deterministic snapshots with readable diffs:

>>> r = test_render(h("button", {"className": "primary"}, "Save"))
... r.assert_text_contains("Save")
... r.find_one(".primary").tag
'button'
... print(r.snapshot())

Snapshot files: ``assert_matches_snapshot_file(path)`` compares
against a golden file; set ``update=True`` (or env
``UI_UPDATE_SNAPSHOTS=1``) to rewrite goldens during development.
"""
from __future__ import annotations

import difflib
import os
import re
from pathlib import Path
from typing import Optional, Union

from whisper_lang.ui.core import VNode, render_html

__all__ = ["test_render", "Rendered", "resolve_tree"]


def resolve_tree(node) -> VNode:
    """Fully resolve function components into a plain element tree."""
    if isinstance(node, str):
        return node  # type: ignore[return-value]
    if callable(node.tag):
        produced = node.tag({**node.props, "children": node.children})
        return resolve_tree(produced)
    return VNode(node.tag, dict(node.props),
                 tuple(resolve_tree(c) if isinstance(c, VNode) else c
                       for c in node.children),
                 node.key)


def _walk(node):
    if isinstance(node, VNode):
        yield node
        for c in node.children:
            yield from _walk(c)


def _text_of(node) -> str:
    if isinstance(node, str):
        return node
    return "".join(_text_of(c) for c in node.children)


_SIMPLE_RE = re.compile(r"^([A-Za-z][\w-]*)?((?:[#.][\w-]+|\[[^\]]+\])*)$")
_PART_RE = re.compile(r"([#.])([\w-]+)|\[([^\]\s=]+)(?:=(\"([^\"]*)\"|'([^']*)'|([^\]]+)))?\]")


def _matches(node: VNode, selector: str) -> bool:
    m = _SIMPLE_RE.match(selector.strip())
    if not m:
        raise ValueError(f"unsupported selector: {selector!r}")
    tag, ident, classes, attrs = m.group(1), None, [], []
    for pm in _PART_RE.finditer(m.group(2) or ""):
        if pm.group(1) == "#":
            ident = pm.group(2)
        elif pm.group(1) == ".":
            classes.append(pm.group(2))
        else:
            value = pm.group(5) or pm.group(6) or pm.group(7) or ""
            attrs.append((pm.group(3), value))
    if tag and node.tag != tag:
        return False
    if ident is not None and node.props.get("id") != ident:
        return False
    own = str(node.props.get("className", node.props.get("class", ""))).split()
    if any(c not in own for c in classes):
        return False
    for name, value in attrs:
        actual = node.props.get(name, node.props.get("class" if name == "class" else name))
        if actual is None or str(actual) != value:
            return False
    return True


class Rendered:
    """Assertions over a resolved tree. All assert_* raise AssertionError
    with the expected/actual context on failure."""

    def __init__(self, node):
        if isinstance(node, VNode):
            self._root = resolve_tree(node)
        elif callable(node):
            produced = node({}) if _accepts_props(node) else node()
            self._root = resolve_tree(produced)
        else:
            raise TypeError(
                f"test_render expects a VNode or component callable, got {type(node).__name__}")

    @property
    def root(self) -> VNode:
        return self._root

    # -- raw views --
    def html(self) -> str:
        return render_html(self._root)

    def text(self) -> str:
        return _text_of(self._root)

    def count(self, tag: str) -> int:
        return sum(1 for n in _walk(self._root) if n.tag == tag.lower())

    # -- queries --
    def find(self, selector: str) -> list:
        return [n for n in _walk(self._root) if _matches(n, selector)]

    def find_one(self, selector: str) -> Optional[VNode]:
        hits = self.find(selector)
        return hits[0] if hits else None

    def exists(self, selector: str) -> bool:
        return self.find_one(selector) is not None

    def attr(self, selector: str, name: str):
        node = self.find_one(selector)
        if node is None:
            raise AssertionError(f"attr({name!r}): no element matches {selector!r}")
        return node.props.get(name)

    # -- assertions --
    def assert_text_contains(self, needle: str) -> "Rendered":
        haystack = self.text()
        if needle not in haystack:
            raise AssertionError(
                f"expected text to contain {needle!r}\nactual text: {haystack!r}")
        return self

    def assert_text_equals(self, expected: str) -> "Rendered":
        actual = " ".join(self.text().split())
        want = " ".join(str(expected).split())
        if actual != want:
            raise AssertionError(f"text mismatch\nexpected: {want!r}\nactual:   {actual!r}")
        return self

    def assert_html_contains(self, needle: str) -> "Rendered":
        out = self.html()
        if needle not in out:
            raise AssertionError(f"expected html to contain {needle!r}\nactual html: {out}")
        return self

    def assert_exists(self, selector: str) -> "Rendered":
        if not self.exists(selector):
            raise AssertionError(f"expected an element matching {selector!r}\nhtml: {self.html()}")
        return self

    def assert_count(self, tag: str, expected: int) -> "Rendered":
        actual = self.count(tag)
        if actual != expected:
            raise AssertionError(f"expected {expected} <{tag}> elements, found {actual}")
        return self

    # -- snapshots --
    def snapshot(self) -> str:
        lines: list = []

        def rec(node, depth):
            pad = "  " * depth
            if isinstance(node, str):
                lines.append(f"{pad}{node!r}")
                return
            attrs = " ".join(f"{k}={node.props[k]!r}" for k in sorted(node.props))
            lines.append(f"{pad}<{node.tag}{' ' + attrs if attrs else ''}>")
            for c in node.children:
                rec(c, depth + 1)
            lines.append(f"{pad}</{node.tag}>")

        rec(self._root, 0)
        return "\n".join(lines)

    def assert_snapshot(self, expected: str) -> "Rendered":
        actual = self.snapshot()
        if actual != expected:
            diff = "\n".join(difflib.unified_diff(
                expected.splitlines(), actual.splitlines(),
                fromfile="expected", tofile="actual", lineterm=""))
            raise AssertionError(f"snapshot mismatch:\n{diff}")
        return self

    def assert_matches_snapshot_file(self, path: Union[str, Path],
                                     update: Optional[bool] = None) -> "Rendered":
        p = Path(path)
        should_update = update if update is not None else \
            os.environ.get("UI_UPDATE_SNAPSHOTS") == "1"
        current = self.snapshot()
        if should_update or not p.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(current + "\n", encoding="utf-8")
            return self
        golden = p.read_text(encoding="utf-8").rstrip("\n")
        if golden != current:
            diff = "\n".join(difflib.unified_diff(
                golden.splitlines(), current.splitlines(),
                fromfile=str(p), tofile="actual", lineterm=""))
            raise AssertionError(
                f"snapshot file mismatch for {p} "
                f"(set UI_UPDATE_SNAPSHOTS=1 to rewrite):\n{diff}")
        return self


def _accepts_props(fn) -> bool:
    try:
        import inspect
        params = [p for p in inspect.signature(fn).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        return len(params) >= 1
    except (TypeError, ValueError):
        return True


def test_render(node) -> Rendered:
    """Render a VNode/component/callable for assertions, no browser."""
    return Rendered(node)
