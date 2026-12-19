"""WHISP-509: std.dom - browser DOM stdlib (in-memory document model).

A faithful in-memory DOM for server-side/testable browser scripting,
interoperable with ``std.ui`` (trees convert to/from VNodes):

>>> doc = Document()
... box = doc.create_element("div", {"id": "app"})
... doc.set_style(box, "color", "red")
... doc.on_click("button", lambda ev: box.set_text("clicked"))
... doc.click(doc.select_one("button"))
... doc.inject_html(box, "<p>Hello <b>DOM</b></p>")

Features: CSS-subset selectors (tag, #id, .class, tag.class,
[attr=value], descendant and child combinators), bubbling events
with stop_propagation/prevent_default, textContent/innerHTML,
classList helpers, style helpers, and an HTML fragment parser
(``inject_html`` / ``Document.from_html``).
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Callable, Iterable, Optional

from whisper_lang.ui.core import VNode, h as vnode, render_html

__all__ = ["Document", "Element", "Event", "VOID_TAGS", "inject_css", "remove_css"]


def inject_css(document, css, style_id="whisper-style", *, nonce=None):
    from whisper_lang.stdlib.dom_css import inject_css as apply_css
    return apply_css(document, css, style_id, nonce=nonce)


def remove_css(document, style_id="whisper-style"):
    from whisper_lang.stdlib.dom_css import remove_css as remove_style
    return remove_style(document, style_id)

VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img",
                       "input", "link", "meta", "source", "track", "wbr"})


class Event:
    def __init__(self, type_: str, target: "Element"):
        self.type = type_
        self.target = target
        self.current_target: Optional[Element] = None
        self.default_prevented = False
        self.propagation_stopped = False

    def prevent_default(self):
        self.default_prevented = True

    def stop_propagation(self):
        self.propagation_stopped = True


class Element:
    __slots__ = ("tag", "attrs", "children", "parent", "_listeners")

    def __init__(self, tag: str, attrs=None):
        self.tag = tag.lower()
        self.attrs = dict(attrs or {})
        self.children: list = []          # Element | str
        self.parent: Optional[Element] = None
        self._listeners: dict = {}

    def __repr__(self):
        ident = self.attrs.get("id")
        return f"<{self.tag}#{ident}>" if ident else f"<{self.tag}>"

    # -- tree ops --
    def append_child(self, child):
        if isinstance(child, Element):
            if child.parent is not None:
                child.parent.remove_child(child)
            child.parent = self
        self.children.append(child)
        return child

    def append(self, *children):
        for c in children:
            self.append_child(c)
        return self

    def remove_child(self, child) -> bool:
        for i, c in enumerate(self.children):
            if c is child:
                self.children.pop(i)
                if isinstance(child, Element):
                    child.parent = None
                return True
        return False

    def remove(self) -> bool:
        return bool(self.parent is not None and self.parent.remove_child(self))

    def element_children(self) -> list:
        return [c for c in self.children if isinstance(c, Element)]

    # -- attributes / classes / style --
    def set_attribute(self, name: str, value) -> None:
        self.attrs[name] = value

    def get_attribute(self, name: str, default=None):
        return self.attrs.get(name, default)

    def remove_attribute(self, name: str) -> bool:
        return self.attrs.pop(name, None) is not None

    def _classes(self) -> list:
        return str(self.attrs.get("class", "")).split()

    def has_class(self, cls: str) -> bool:
        return cls in self._classes()

    def add_class(self, cls: str) -> None:
        classes = self._classes()
        if cls not in classes:
            classes.append(cls)
            self.attrs["class"] = " ".join(classes)

    def remove_class(self, cls: str) -> None:
        classes = [c for c in self._classes() if c != cls]
        if classes:
            self.attrs["class"] = " ".join(classes)
        else:
            self.attrs.pop("class", None)

    def toggle_class(self, cls: str) -> bool:
        if self.has_class(cls):
            self.remove_class(cls)
            return False
        self.add_class(cls)
        return True

    def _style_dict(self) -> dict:
        raw = str(self.attrs.get("style", "") or "")
        out = {}
        for part in raw.split(";"):
            if ":" in part:
                k, v = part.split(":", 1)
                out[k.strip()] = v.strip()
        return out

    def set_style(self, prop: str, value: str) -> None:
        style = self._style_dict()
        if value is None or value == "":
            style.pop(prop, None)
        else:
            style[prop] = str(value)
        if style:
            self.attrs["style"] = "; ".join(f"{k}: {v}" for k, v in style.items())
        else:
            self.attrs.pop("style", None)

    def get_style(self, prop: str, default=None):
        return self._style_dict().get(prop, default)

    # -- text / html --
    @property
    def text_content(self) -> str:
        parts = []
        for c in self.children:
            parts.append(c.text_content if isinstance(c, Element) else str(c))
        return "".join(parts)

    @text_content.setter
    def text_content(self, value) -> None:
        for c in self.element_children():
            c.parent = None
        self.children = [str(value)]

    def set_text(self, value) -> "Element":
        self.text_content = value
        return self

    @property
    def inner_html(self) -> str:
        return "".join(to_html(c) if isinstance(c, Element)
                       else _escape_text(str(c)) for c in self.children)

    @inner_html.setter
    def inner_html(self, markup: str) -> None:
        for c in self.element_children():
            c.parent = None
        self.children = []
        doc = parse_fragment(markup)
        for child in list(doc.root.children):
            doc.root.remove_child(child) if isinstance(child, Element) else None
            self.append_child(child)

    def to_vnode(self) -> VNode:
        return vnode(self.tag, dict(self.attrs),
                     *[c.to_vnode() if isinstance(c, Element) else c
                       for c in self.children])


def _escape_text(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_html(node) -> str:
    if isinstance(node, Element):
        return render_html(node.to_vnode())
    return _escape_text(str(node))


# --------------------------------------------------------------------------
# selectors (CSS subset)
# --------------------------------------------------------------------------
_SIMPLE_RE = re.compile(r"^([A-Za-z][\w-]*)?((?:[#.][\w-]+|\[[^\]]+\])*)$")
_PART_RE = re.compile(r"([#.])([\w-]+)|\[([^\]=~|^$*\s]+)(?:\s*([~|^$*]?=)\s*"
                      r"(?:\"([^\"]*)\"|'([^']*)'|([^\]]+)))?\]")


def _parse_simple(token: str):
    m = _SIMPLE_RE.match(token)
    if not m:
        raise ValueError(f"unsupported selector component: {token!r}")
    tag = m.group(1).lower() if m.group(1) else None
    ident, classes, attrs = None, [], []
    for pm in _PART_RE.finditer(m.group(2) or ""):
        if pm.group(1) == "#":
            ident = pm.group(2)
        elif pm.group(1) == ".":
            classes.append(pm.group(2))
        else:
            name, op = pm.group(3), pm.group(4)
            value = pm.group(5) or pm.group(6) or pm.group(7) or ""
            attrs.append((name, op, value.strip()))
    return tag, ident, classes, attrs


def _parse_selector(selector: str) -> list:
    """[(combinator_to_previous, simple_parts)] left to right."""
    tokens = re.findall(r">|[^\s>]+", selector)
    if not tokens:
        raise ValueError("empty selector")
    steps = []
    combinator = " "
    for tok in tokens:
        if tok == ">":
            combinator = ">"
            continue
        steps.append((combinator, _parse_simple(tok)))
        combinator = " "
    return steps


def _matches_simple(el: Element, simple) -> bool:
    tag, ident, classes, attrs = simple
    if tag is not None and el.tag != tag:
        return False
    if ident is not None and el.attrs.get("id") != ident:
        return False
    if any(not el.has_class(c) for c in classes):
        return False
    for name, op, value in attrs:
        actual = el.attrs.get(name)
        if actual is None:
            return False
        actual = str(actual)
        if op in (None, ""):
            continue
        if op == "=" and actual != value:
            return False
        if op == "~=" and value not in actual.split():
            return False
        if op == "|=" and not (actual == value or actual.startswith(value + "-")):
            return False
        if op == "^=" and not actual.startswith(value):
            return False
        if op == "$=" and not actual.endswith(value):
            return False
        if op == "*=" and value not in actual:
            return False
    return True


def _matches_steps(el: Element, steps: list) -> bool:
    if not _matches_simple(el, steps[-1][1]):
        return False
    if len(steps) == 1:
        return True
    combinator = steps[-1][0]
    if combinator == ">":
        parent = el.parent
        return parent is not None and _matches_steps(parent, steps[:-1])
    ancestor = el.parent
    while ancestor is not None:
        if _matches_steps(ancestor, steps[:-1]):
            return True
        ancestor = ancestor.parent
    return False


def _walk(el: Element):
    yield el
    for c in el.children:
        if isinstance(c, Element):
            yield from _walk(c)


# --------------------------------------------------------------------------
# document
# --------------------------------------------------------------------------
class Document:
    def __init__(self, root: Optional[Element] = None):
        self.root = root or Element("#document")

    @classmethod
    def from_html(cls, markup: str) -> "Document":
        return parse_fragment(markup)

    def create_element(self, tag: str, attrs=None, text=None) -> Element:
        el = Element(tag, attrs)
        if text is not None:
            el.children.append(str(text))
        return el

    def append_child(self, child) -> Element:
        return self.root.append_child(child)

    def get_element_by_id(self, ident: str) -> Optional[Element]:
        for el in _walk(self.root):
            if el.attrs.get("id") == ident:
                return el
        return None

    def select(self, selector: str) -> list:
        steps = _parse_selector(selector)
        return [el for el in _walk(self.root)
                if el is not self.root and _matches_steps(el, steps)]

    def select_one(self, selector: str) -> Optional[Element]:
        hits = self.select(selector)
        return hits[0] if hits else None

    # -- events --
    def on(self, target, event: str, fn: Callable) -> None:
        el = self._resolve(target)
        el._listeners.setdefault(event, []).append(fn)

    def on_click(self, target, fn: Callable) -> None:
        self.on(target, "click", fn)

    def dispatch(self, target, event_type: str) -> Event:
        el = self._resolve(target)
        event = Event(event_type, el)
        node: Optional[Element] = el
        while node is not None:
            event.current_target = node
            for fn in list(node._listeners.get(event_type, [])):
                fn(event)
            if event.propagation_stopped:
                break
            node = node.parent
        return event

    def click(self, target) -> Event:
        return self.dispatch(target, "click")

    # -- convenience (ticket API: select/on_click/set_style/inject_html) --
    def _resolve(self, target) -> Element:
        if isinstance(target, Element):
            return target
        hit = self.select_one(str(target))
        if hit is None:
            raise LookupError(f"no element matches {target!r}")
        return hit

    def set_style(self, target, prop: str, value: str) -> Element:
        el = self._resolve(target)
        el.set_style(prop, value)
        return el

    def inject_html(self, target, markup: str) -> Element:
        el = self._resolve(target)
        el.inner_html = markup
        return el

    def to_html(self) -> str:
        return "".join(to_html(c) if isinstance(c, Element) else _escape_text(str(c))
                       for c in self.root.children)


# --------------------------------------------------------------------------
# HTML fragment parsing
# --------------------------------------------------------------------------
class _FragmentParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Element("#document")
        self._stack = [self.root]

    def handle_starttag(self, tag, attrs):
        el = Element(tag, {k: (True if v is None else v) for k, v in attrs})
        self._stack[-1].append_child(el)
        if tag.lower() not in VOID_TAGS:
            self._stack.append(el)

    def handle_startendtag(self, tag, attrs):
        el = Element(tag, {k: (True if v is None else v) for k, v in attrs})
        self._stack[-1].append_child(el)

    def handle_endtag(self, tag):
        tag = tag.lower()
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == tag:
                del self._stack[i:]
                return

    def handle_data(self, data):
        if data:
            self._stack[-1].children.append(data)


def parse_fragment(markup: str) -> Document:
    parser = _FragmentParser()
    parser.feed(markup or "")
    parser.close()
    return Document(parser.root)
