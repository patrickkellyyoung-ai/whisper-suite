"""Searchable stdlib documentation site for Whisper Lang (`wh doc --serve`).

Indexes Markdown documentation into heading-level sections, builds an
inverted index with simple TF-IDF-style scoring, and serves:

  GET /                 HTML index of all documents and sections
  GET /doc/<slug>       rendered single document (escaped, <pre>-style)
  GET /search?q=...     JSON search results

Stdlib only. No third-party packages, no network access beyond the bind address.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

_TOKEN = re.compile(r"[a-z0-9_]+")
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_STOP = frozenset({"a", "an", "and", "the", "of", "to", "in", "is", "it", "for", "on", "with", "as", "or", "be", "by"})


@dataclass
class Section:
    doc: str
    title: str
    anchor: str
    level: int
    body: str


@dataclass
class DocIndex:
    sections: List[Section] = field(default_factory=list)
    postings: Dict[str, Dict[int, int]] = field(default_factory=dict)
    docs: Dict[str, str] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.sections)

    def search(self, query: str, limit: int = 10) -> List[dict]:
        terms = [t for t in _TOKEN.findall(query.lower()) if t not in _STOP]
        if not terms or not self.sections:
            return []
        scores: Dict[int, float] = {}
        for term in set(terms):
            hits = self.postings.get(term)
            if not hits:
                continue
            idf = math.log(1 + self.n / len(hits)) + 1.0
            for sid, tf in hits.items():
                scores[sid] = scores.get(sid, 0.0) + idf * (1 + math.log(tf))
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        out = []
        for sid, score in ranked:
            s = self.sections[sid]
            out.append({
                "doc": s.doc,
                "title": s.title,
                "anchor": s.anchor,
                "score": round(score, 4),
                "snippet": _snippet(s.body, terms),
            })
        return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _snippet(body: str, terms: List[str], width: int = 160) -> str:
    flat = " ".join(body.split())
    low = flat.lower()
    pos = min((low.find(t) for t in terms if low.find(t) >= 0), default=0)
    start = max(0, pos - 40)
    text = flat[start:start + width]
    return ("..." if start else "") + text + ("..." if start + width < len(flat) else "")


def split_sections(doc: str, text: str) -> List[Section]:
    """Split Markdown into sections at every heading. Headings inside fenced code are ignored."""
    sections: List[Section] = []
    cur_title, cur_level, cur_lines = doc, 0, []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            if cur_lines or cur_level:
                sections.append(_make(doc, cur_title, cur_level, cur_lines))
            cur_title, cur_level, cur_lines = m.group(2), len(m.group(1)), []
        else:
            cur_lines.append(line)
    sections.append(_make(doc, cur_title, cur_level, cur_lines))
    return [s for s in sections if s.body.strip() or s.level]


def _make(doc: str, title: str, level: int, lines: List[str]) -> Section:
    return Section(doc=doc, title=title, anchor=_slug(title), level=level, body="\n".join(lines).strip())


def build_index(docs_dir: Path) -> DocIndex:
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"docs directory not found: {docs_dir}")
    idx = DocIndex()
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        doc = path.stem
        idx.docs[doc] = text
        for sec in split_sections(doc, text):
            sid = len(idx.sections)
            idx.sections.append(sec)
            words = [w for w in _TOKEN.findall((sec.title + " " + sec.body).lower()) if w not in _STOP]
            for w in words:
                bucket = idx.postings.setdefault(w, {})
                bucket[sid] = bucket.get(sid, 0) + 1
    return idx


def render_index(idx: DocIndex) -> str:
    rows = []
    for doc in sorted(idx.docs):
        rows.append(f'<li><a href="/doc/{html.escape(doc)}">{html.escape(doc)}</a></li>')
    return (
        "<!doctype html><meta charset='utf-8'><title>Whisper Lang docs</title>"
        "<h1>Whisper Lang documentation</h1>"
        "<form action='/search'><input name='q' autofocus><button>Search</button></form>"
        f"<p>{len(idx.docs)} documents, {idx.n} sections.</p><ul>{''.join(rows)}</ul>"
    )


def render_doc(idx: DocIndex, doc: str) -> Optional[str]:
    text = idx.docs.get(doc)
    if text is None:
        return None
    return (
        "<!doctype html><meta charset='utf-8'>"
        f"<title>{html.escape(doc)}</title><p><a href='/'>&larr; index</a></p>"
        f"<pre>{html.escape(text)}</pre>"
    )


def make_handler(idx: DocIndex):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002 - keep test/CLI output quiet
            return

        def _send(self, code: int, body: str, ctype: str) -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(200, render_index(idx), "text/html; charset=utf-8")
            if url.path.startswith("/doc/"):
                page = render_doc(idx, unquote(url.path[len("/doc/"):]))
                if page is None:
                    return self._send(404, "<h1>Not found</h1>", "text/html; charset=utf-8")
                return self._send(200, page, "text/html; charset=utf-8")
            if url.path == "/search":
                q = parse_qs(url.query).get("q", [""])[0]
                payload = {"query": q, "results": idx.search(q)}
                return self._send(200, json.dumps(payload, indent=2), "application/json")
            self._send(404, "<h1>Not found</h1>", "text/html; charset=utf-8")

    return Handler


def serve(idx: DocIndex, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Return a bound server; call serve_forever() or shutdown() on it."""
    return ThreadingHTTPServer((host, port), make_handler(idx))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="wh doc")
    ap.add_argument("--docs", default=str(Path(__file__).resolve().parents[2] / "docs"))
    ap.add_argument("--serve", action="store_true", help="serve the docs site")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--search", metavar="QUERY", help="print search results as JSON and exit")
    args = ap.parse_args(argv)
    idx = build_index(Path(args.docs))
    if args.search is not None:
        print(json.dumps(idx.search(args.search), indent=2))
        return 0
    if args.serve:
        srv = serve(idx, port=args.port)
        print(f"Serving {idx.n} sections from {len(idx.docs)} docs at http://127.0.0.1:{srv.server_port}/")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0
    print(f"Indexed {len(idx.docs)} docs, {idx.n} sections, {len(idx.postings)} terms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
