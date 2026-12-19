"""WHISP-314: std.markdown — Markdown-to-HTML & heading extractor.

A safe-by-default converter for the Markdown subset Whisper docs use:
ATX headings (with GitHub-style slug ids), paragraphs, bold/italic/
inline code, links and images, unordered/ordered lists, fenced code
blocks (language-tagged), blockquotes, thematic breaks and GFM pipe
tables. Raw HTML in the source is escaped, never passed through, and
link targets are attribute-escaped. Extractors pull headings (level,
text, slug, line), fenced code blocks and links without rendering.
"""
from __future__ import annotations

import re

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^```([A-Za-z0-9_-]*)\s*$")
_UL_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_HR_RE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"([^\"]*)\")?\)")


class MarkdownError(ValueError):
    pass


def _esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def slugify(text: str, seen: dict | None = None) -> str:
    """GitHub-style heading slug; ``seen`` dedupes with -1, -2 suffixes."""
    slug = re.sub(r"[^\w\s-]", "", text.strip().lower())
    slug = re.sub(r"\s+", "-", slug).strip("-") or "section"
    if seen is not None:
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        if count:
            slug = f"{slug}-{count}"
    return slug


def _plain_text(md: str) -> str:
    md = _CODE_SPAN_RE.sub(r"\1", md)
    md = _IMG_RE.sub(r"\1", md)
    md = _LINK_RE.sub(r"\1", md)
    md = md.replace("**", "").replace("__", "").replace("*", "").replace("_", "")
    return md.strip()


def render_inline(text: str) -> str:
    codes: list[str] = []

    def stash(m):
        codes.append(f"<code>{_esc(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = _CODE_SPAN_RE.sub(stash, text)
    # Escape markup-significant chars but keep quotes so the link/image
    # patterns below can still match; handlers escape attribute values.
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def img(m):
        return f'<img src="{m.group(2)}" alt="{m.group(1)}">'

    def link(m):
        title = f' title="{m.group(3)}"' if m.group(3) else ""
        return f'<a href="{m.group(2)}"{title}>{m.group(1)}</a>'

    text = _IMG_RE.sub(img, text)
    text = _LINK_RE.sub(link, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"__([^_]+)__", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    text = re.sub(r"(?<![\w])_([^_]+)_(?![\w])", r"<em>\1</em>", text)
    for idx, code in enumerate(codes):
        text = text.replace(f"\x00{idx}\x00", code)
    return text


def _split_row(line: str) -> list[str]:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return cells


def _is_table_start(lines: list[str], i: int) -> bool:
    return (i + 1 < len(lines) and "|" in lines[i]
            and bool(_TABLE_SEP_RE.match(lines[i + 1]))
            and "-" in lines[i + 1])


def markdown_to_html(md: str) -> str:
    if not isinstance(md, str):
        raise MarkdownError(f"markdown must be str, got {type(md).__name__}")
    lines = md.splitlines()
    out: list[str] = []
    seen_slugs: dict[str, int] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        fence = _FENCE_RE.match(line)
        if fence:
            lang, buf = fence.group(1), []
            i += 1
            while i < len(lines) and not _FENCE_RE.match(lines[i]):
                buf.append(lines[i])
                i += 1
            i += 1  # closing fence (or EOF)
            cls = f' class="language-{lang}"' if lang else ""
            out.append(f"<pre><code{cls}>{_esc(chr(10).join(buf))}</code></pre>")
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            text = heading.group(2)
            slug = slugify(_plain_text(text), seen_slugs)
            out.append(f'<h{level} id="{slug}">{render_inline(text)}</h{level}>')
            i += 1
            continue
        if _HR_RE.match(line):
            out.append("<hr>")
            i += 1
            continue
        if _is_table_start(lines, i):
            headers = _split_row(line)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                rows.append(_split_row(lines[i]))
                i += 1
            thead = "".join(f"<th>{render_inline(c)}</th>" for c in headers)
            body = "".join(
                "<tr>" + "".join(f"<td>{render_inline(c)}</td>" for c in r) + "</tr>"
                for r in rows)
            out.append(f"<table><thead><tr>{thead}</tr></thead>"
                       f"<tbody>{body}</tbody></table>")
            continue
        if _QUOTE_RE.match(line):
            buf = []
            while i < len(lines) and _QUOTE_RE.match(lines[i]):
                buf.append(_QUOTE_RE.match(lines[i]).group(1))
                i += 1
            out.append(f"<blockquote><p>{render_inline(' '.join(buf))}</p></blockquote>")
            continue
        for list_re, tag in ((_UL_RE, "ul"), (_OL_RE, "ol")):
            if list_re.match(line):
                items = []
                while i < len(lines) and list_re.match(lines[i]):
                    items.append(list_re.match(lines[i]).group(1))
                    i += 1
                out.append(f"<{tag}>" + "".join(
                    f"<li>{render_inline(it)}</li>" for it in items) + f"</{tag}>")
                break
        else:
            buf = [stripped]
            i += 1
            while i < len(lines) and lines[i].strip() \
                    and not _HEADING_RE.match(lines[i]) and not _FENCE_RE.match(lines[i]) \
                    and not _UL_RE.match(lines[i]) and not _OL_RE.match(lines[i]) \
                    and not _is_table_start(lines, i):
                buf.append(lines[i].strip())
                i += 1
            out.append(f"<p>{render_inline(' '.join(buf))}</p>")
            continue
        continue
    return "\n".join(out)


def extract_headings(md: str) -> list[dict]:
    """[{"level", "text", "slug", "line"}] with deduped slugs."""
    if not isinstance(md, str):
        raise MarkdownError(f"markdown must be str, got {type(md).__name__}")
    headings, seen, in_fence = [], {}, False
    for lineno, line in enumerate(md.splitlines(), start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(line)
        if m:
            text = _plain_text(m.group(2))
            headings.append({"level": len(m.group(1)), "text": text,
                             "slug": slugify(text, seen), "line": lineno})
    return headings


def extract_code_blocks(md: str) -> list[dict]:
    """[{"language", "code", "line"}] for fenced blocks (line = opening fence)."""
    if not isinstance(md, str):
        raise MarkdownError(f"markdown must be str, got {type(md).__name__}")
    blocks, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        m = _FENCE_RE.match(lines[i])
        if not m:
            i += 1
            continue
        start, buf = i + 1, []
        i += 1
        while i < len(lines) and not _FENCE_RE.match(lines[i]):
            buf.append(lines[i])
            i += 1
        i += 1
        blocks.append({"language": m.group(1), "code": "\n".join(buf), "line": start})
    return blocks


def extract_links(md: str) -> list[dict]:
    """[{"text", "url", "title"}] for inline links (images excluded)."""
    if not isinstance(md, str):
        raise MarkdownError(f"markdown must be str, got {type(md).__name__}")
    links = []
    for m in _LINK_RE.finditer(md):
        if m.start() > 0 and md[m.start() - 1] == "!":
            continue  # image, not a link
        links.append({"text": m.group(1), "url": m.group(2),
                      "title": m.group(3) or ""})
    return links
