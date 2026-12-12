"""APEX-054: combined regex text search and indexed symbol search.

Two engines over one corpus (the `.gitignore`-respecting file list
from `apex.coding.repo_scan`):

* **Text search** - literal or regex matching per line, returning the
  exact file, 1-based line/column, and trimmed snippet of every hit.
* **Symbol search** - definition lookup: Python via `ast` (classes,
  functions, methods with qualified names, imports), JavaScript/
  TypeScript and Rust via targeted declaration extractors. Hits carry
  the same file/line/col/snippet contract, so one result type serves
  both engines.

`combined_search` runs both and deduplicates overlaps (a symbol hit
on the same line as a text hit merges into one record tagged with
both kinds). Results are deterministically ordered by
(path, line, col) and capped with an explicit `truncated` flag -
never silently cut off.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from apex.coding.repo_scan import scan_repository

MAX_SNIPPET = 200


@dataclass
class SearchHit:
    path: str  # posix, relative to search root
    line: int  # 1-based
    col: int  # 1-based character column of the match start
    snippet: str
    match: str
    kind: str  # "regex" | "literal" | "symbol"

    def to_dict(self) -> dict:
        return {"path": self.path, "line": self.line, "col": self.col,
                "snippet": self.snippet, "match": self.match, "kind": self.kind}


@dataclass
class SearchReport:
    query: str
    hits: list[SearchHit] = field(default_factory=list)
    truncated: bool = False
    files_scanned: int = 0

    def to_dict(self) -> dict:
        return {"query": self.query, "truncated": self.truncated,
                "files_scanned": self.files_scanned,
                "hits": [h.to_dict() for h in self.hits]}


def _corpus(root: Path) -> list[tuple[Path, str]]:
    inventory = scan_repository(root)
    return [(root / f.path, f.path) for f in inventory.files]


def _read_lines(path: Path) -> list[str] | None:
    try:
        return path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError):
        return None


# ---------------------------------------------------------------------------
def search_text(root, pattern: str, *, regex: bool = True,
                case_sensitive: bool = False, max_results: int = 200) -> SearchReport:
    """Literal or regex search over every inventoried file."""
    root = Path(root)
    flags = 0 if case_sensitive else re.IGNORECASE
    compiled = re.compile(pattern, flags) if regex else None
    report = SearchReport(query=pattern)
    corpus = _corpus(root)
    report.files_scanned = len(corpus)
    for abs_path, rel in corpus:
        lines = _read_lines(abs_path)
        if lines is None:
            continue
        for lineno, line in enumerate(lines, start=1):
            if regex:
                matches = list(compiled.finditer(line))
            else:
                needle = pattern if case_sensitive else pattern.lower()
                haystack = line if case_sensitive else line.lower()
                matches = []
                start = 0
                while True:
                    at = haystack.find(needle, start)
                    if at < 0:
                        break
                    matches.append(at)
                    start = at + max(1, len(needle))
                matches = [type("M", (), {"start": lambda self, a=a: a,
                                            "group": lambda self, a=a: line[a:a + len(pattern)]})()
                           for a in matches]
            for m in matches:
                if len(report.hits) >= max_results:
                    report.truncated = True
                    return report
                report.hits.append(SearchHit(
                    path=rel, line=lineno, col=m.start() + 1,
                    snippet=line.strip()[:MAX_SNIPPET],
                    match=m.group(0), kind="regex" if regex else "literal"))
    report.hits.sort(key=lambda h: (h.path, h.line, h.col))
    return report


# ---------------------------------------------------------------------------
# Symbol extraction
# ---------------------------------------------------------------------------
def _python_symbols(text: str, rel: str) -> list[SearchHit]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines()
    hits: list[SearchHit] = []

    def add(name: str, qualname: str, lineno: int, col: int) -> None:
        snippet = lines[lineno - 1].strip()[:MAX_SNIPPET] if 0 < lineno <= len(lines) else ""
        # Report the column of the NAME token itself, not the keyword:
        # search from the node's own column offset within its line.
        if 0 < lineno <= len(lines):
            raw_line = lines[lineno - 1]
            m = re.search(rf"\b{re.escape(name)}\b", raw_line[max(0, col - 1):])
            if m:
                col = max(0, col - 1) + m.start() + 1
        hits.append(SearchHit(path=rel, line=lineno, col=col,
                              snippet=snippet, match=qualname, kind="symbol"))

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qual = f"{prefix}{child.name}"
                add(child.name, qual, child.lineno, (child.col_offset or 0) + 1)
                visit(child, qual + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}{child.name}"
                add(child.name, qual, child.lineno, (child.col_offset or 0) + 1)
                visit(child, qual + ".")
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    add(alias.name, alias.name, child.lineno, (child.col_offset or 0) + 1)
            elif isinstance(child, ast.ImportFrom):
                for alias in child.names:
                    add(alias.name, alias.name, child.lineno, (child.col_offset or 0) + 1)
            else:
                visit(child, prefix)

    visit(tree, "")
    return hits


_JS_SYMBOL_RES = [
    re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\("),
    re.compile(r"\bclass\s+([A-Za-z_$][\w$]*)\b"),
    re.compile(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:function\b|\()"),
    re.compile(r"\bexport\s+(?:default\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*)"),
]
_RUST_SYMBOL_RES = [
    re.compile(r"\bfn\s+([A-Za-z_][\w]*)\s*(?:<|\()"),
    re.compile(r"\b(?:pub\s+)?(?:struct|enum|trait)\s+([A-Za-z_][\w]*)"),
    re.compile(r"\bimpl(?:\s*<[^>]*>)?\s+([A-Za-z_][\w]*)"),
]


def _regex_symbols(text: str, rel: str, patterns) -> list[SearchHit]:
    hits: list[SearchHit] = []
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        for pattern in patterns:
            for m in pattern.finditer(line):
                name = m.group(1)
                hits.append(SearchHit(path=rel, line=lineno, col=m.start(1) + 1,
                                      snippet=line.strip()[:MAX_SNIPPET],
                                      match=name, kind="symbol"))
    return hits


_SYMBOL_EXTRACTORS = {
    ".py": _python_symbols,
    ".js": lambda t, r: _regex_symbols(t, r, _JS_SYMBOL_RES),
    ".mjs": lambda t, r: _regex_symbols(t, r, _JS_SYMBOL_RES),
    ".cjs": lambda t, r: _regex_symbols(t, r, _JS_SYMBOL_RES),
    ".ts": lambda t, r: _regex_symbols(t, r, _JS_SYMBOL_RES),
    ".tsx": lambda t, r: _regex_symbols(t, r, _JS_SYMBOL_RES),
    ".rs": lambda t, r: _regex_symbols(t, r, _RUST_SYMBOL_RES),
}


def search_symbol(root, name: str, *, max_results: int = 200) -> SearchReport:
    """Find definitions/imports of `name` (exact or qualified match).

    A query matches a symbol when it equals the bare name or the full
    qualified name (e.g. ``Foo.bar``)."""
    root = Path(root)
    report = SearchReport(query=name)
    corpus = _corpus(root)
    report.files_scanned = len(corpus)
    for abs_path, rel in corpus:
        extractor = _SYMBOL_EXTRACTORS.get(abs_path.suffix.lower())
        if not extractor:
            continue
        try:
            text = abs_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for hit in extractor(text, rel):
            if hit.match == name or hit.match.rsplit(".", 1)[-1] == name:
                if len(report.hits) >= max_results:
                    report.truncated = True
                    return report
                report.hits.append(hit)
    report.hits.sort(key=lambda h: (h.path, h.line, h.col))
    return report


def combined_search(root, query: str, *, regex: bool = True,
                    case_sensitive: bool = False,
                    max_results: int = 200) -> SearchReport:
    """Symbol search + text search, deduplicated by (path, line, col)."""
    sym = search_symbol(root, query, max_results=max_results)
    txt = search_text(root, query, regex=regex,
                      case_sensitive=case_sensitive, max_results=max_results)
    merged: dict[tuple[str, int, int], SearchHit] = {}
    for hit in sym.hits + txt.hits:
        key = (hit.path, hit.line, hit.col)
        existing = merged.get(key)
        if existing is None:
            merged[key] = hit
        elif existing.kind != hit.kind:
            existing.kind = "symbol+regex" if regex else "symbol+literal"
    report = SearchReport(query=query, truncated=sym.truncated or txt.truncated,
                          files_scanned=sym.files_scanned)
    report.hits = sorted(merged.values(), key=lambda h: (h.path, h.line, h.col))[:max_results]
    return report


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: python -m apex.coding.code_search <root> <query> [--symbol|--literal]", file=sys.stderr)
        return 2
    root, query = argv[0], argv[1]
    mode = argv[2] if len(argv) > 2 else "combined"
    if mode == "--symbol":
        report = search_symbol(root, query)
    elif mode == "--literal":
        report = search_text(root, query, regex=False)
    else:
        report = combined_search(root, query)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SearchHit",
    "SearchReport",
    "combined_search",
    "search_symbol",
    "search_text",
]
