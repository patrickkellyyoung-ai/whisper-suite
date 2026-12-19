"""WHISP-313: std.html — safe escaper & lightweight DOM/tag parser.

Stdlib-only HTML handling for Whisper programs: ``escape`` for safe
interpolation into markup, a forgiving DOM parser (built on
``html.parser``; script/style bodies are never executed and are kept
out of text extraction), and extractors for links, visible text,
tables and metadata (title / meta tags / charset). Malformed markup is
tolerated the way browsers tolerate it: unclosed tags are closed at
EOF, stray end tags ignored.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input",
             "link", "meta", "param", "source", "track", "wbr"}
_SKIP_TEXT = {"script", "style"}


class HtmlError(ValueError):
    pass


def escape(text, quote: bool = True) -> str:
    """Escape text for safe inclusion in HTML (and quoted attributes)."""
    if not isinstance(text, str):
        text = str(text)
    out = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    if quote:
        out = out.replace('"', "&quot;").replace("'", "&#x27;")
    return out


class Node:
    """Lightweight DOM node: element children interleaved with text."""

    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: dict | None = None):
        self.tag = tag
        self.attrs = dict(attrs or {})
        self.children: list = []  # Node | str

    def find_all(self, tag: str) -> list["Node"]:
        tag = tag.lower()
        found = []
        stack = list(reversed(self.children))
        while stack:
            item = stack.pop()
            if isinstance(item, Node):
                if item.tag == tag:
                    found.append(item)
                stack.extend(reversed(item.children))
        return found

    def find(self, tag: str) -> "Node | None":
        hits = self.find_all(tag)
        return hits[0] if hits else None

    def text_content(self, _skip: bool = False) -> str:
        parts = []
        for child in self.children:
            if isinstance(child, str):
                if not _skip:
                    parts.append(child)
            else:
                parts.append(child.text_content(_skip or child.tag in _SKIP_TEXT))
        return "".join(parts)

    def __repr__(self):
        return f"Node({self.tag!r}, attrs={self.attrs!r}, children={len(self.children)})"


class _TreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("[document]")
        self._stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag.lower(), {k.lower(): (v if v is not None else "") for k, v in attrs})
        self._stack[-1].children.append(node)
        if node.tag not in VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self._stack[-1].children.append(
            Node(tag.lower(), {k.lower(): (v if v is not None else "") for k, v in attrs}))

    def handle_endtag(self, tag):
        tag = tag.lower()
        for idx in range(len(self._stack) - 1, 0, -1):
            if self._stack[idx].tag == tag:
                del self._stack[idx:]  # implicitly close anything left open above
                return
        # stray end tag: ignore

    def handle_data(self, data):
        if data:
            self._stack[-1].children.append(data)


def parse(html_text: str) -> Node:
    if not isinstance(html_text, str):
        raise HtmlError(f"html must be str, got {type(html_text).__name__}")
    builder = _TreeBuilder()
    builder.feed(html_text)
    builder.close()
    return builder.root


_WS = re.compile(r"\s+")


def _clean(text: str) -> str:
    return _WS.sub(" ", text).strip()


def extract_text(html_text: str) -> str:
    """Visible text (script/style excluded), whitespace-collapsed."""
    return _clean(parse(html_text).text_content())


def extract_links(html_text: str) -> list[dict]:
    """All anchors: [{"href": ..., "text": ...}] in document order."""
    root = parse(html_text)
    links = []
    for a in root.find_all("a"):
        href = a.attrs.get("href", "")
        links.append({"href": href, "text": _clean(a.text_content())})
    return links


def extract_tables(html_text: str) -> list[list[list[str]]]:
    """Tables as list[table][row][cell text], header rows included."""
    root = parse(html_text)
    tables = []
    for table in root.find_all("table"):
        rows = []
        for tr in _descendants(table, "tr"):
            cells = [_clean(c.text_content()) for c in tr.children
                     if isinstance(c, Node) and c.tag in ("td", "th")]
            if cells:
                rows.append(cells)
        if rows:
            tables.append(rows)
    return tables


def _descendants(node: Node, tag: str) -> list[Node]:
    out = []
    for child in node.children:
        if isinstance(child, Node):
            if child.tag == tag:
                out.append(child)
            out.extend(_descendants(child, tag))
    return out


def extract_metadata(html_text: str) -> dict:
    """{"title": str, "meta": {name-or-property: content}, "charset": str|None}"""
    root = parse(html_text)
    title_node = root.find("title")
    meta, charset = {}, None
    for m in root.find_all("meta"):
        key = m.attrs.get("name") or m.attrs.get("property")
        if key:
            meta[key.lower()] = m.attrs.get("content", "")
        if m.attrs.get("charset"):
            charset = m.attrs["charset"]
        http_equiv = m.attrs.get("http-equiv", "").lower()
        if http_equiv == "content-type":
            found = re.search(r"charset=([\w-]+)", m.attrs.get("content", ""), re.I)
            if found:
                charset = found.group(1)
    return {"title": _clean(title_node.text_content()) if title_node else "",
            "meta": meta, "charset": charset}
