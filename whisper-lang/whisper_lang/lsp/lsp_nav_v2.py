"""LSP v2 symbol navigation: definitions, references, and workspace search.

Indexing uses Whisper's lexer, so comment and string contents never become
symbols. Positions and returned ranges use the Language Server Protocol's
zero-based UTF-16 columns. Open document contents shadow their on-disk files;
workspace traversal is bounded and ignores generated/dependency directories.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from whisper_lang.frontend.lexer import LexerError, Token, tokenize

__all__ = ["NavigationIndex", "Symbol", "uri_to_path", "main"]

_DECLARATIONS = {
    "fn": 12, "fun": 12, "type": 5, "struct": 23, "enum": 10,
    "let": 13, "var": 13, "mut": 13, "const": 14,
}
_ASSIGNMENTS = frozenset({"=", "+=", "-=", "*=", "/=", "**="})
_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "target",
    "build", "dist", "__pycache__", ".pytest_cache", ".whisper_cache",
})
MAX_FILE_BYTES = 1024 * 1024
MAX_WORKSPACE_FILES = 3000
MAX_WORKSPACE_BYTES = 32 * 1024 * 1024
MAX_SYMBOL_RESULTS = 1000


@dataclass(frozen=True)
class Symbol:
    name: str
    kind: int
    uri: str
    line: int
    start: int
    end: int
    declaration: bool = False

    def location(self) -> dict:
        return {
            "uri": self.uri,
            "range": {
                "start": {"line": self.line, "character": self.start},
                "end": {"line": self.line, "character": self.end},
            },
        }


class NavigationIndex:
    """Navigation index over open documents and bounded workspace ``.wh`` files."""

    def __init__(self, workspace_roots=()) -> None:
        self.documents: dict[str, str] = {}
        self.workspace_roots: tuple[Path, ...] = ()
        self._cache: dict[str, tuple[object, list[Token], list[Symbol]]] = {}
        self.set_workspace_roots(workspace_roots)

    def set_workspace_roots(self, roots) -> None:
        resolved = []
        for root in roots or ():
            path = uri_to_path(root) if isinstance(root, str) and "://" in root else Path(root)
            if path is not None:
                try:
                    path = path.expanduser().resolve()
                except (OSError, RuntimeError):
                    continue
                if path.is_dir() and path not in resolved:
                    resolved.append(path)
        self.workspace_roots = tuple(resolved)
        self._cache.clear()

    def update_document(self, uri: str, text: str) -> None:
        if not isinstance(uri, str) or not uri or not isinstance(text, str):
            raise ValueError("document URI and source text must be strings")
        self.documents[uri] = text
        self._cache.pop(uri, None)

    def remove_document(self, uri: str) -> None:
        self.documents.pop(uri, None)
        self._cache.pop(uri, None)

    def definition(self, uri: str, position: dict) -> dict | None:
        """Return the preferred declaration location at a document position."""
        name = self._name_at(uri, position)
        if name is None:
            return None
        matches = [symbol for _source_uri, _text, symbols in self._all_sources()
                   for symbol in symbols if symbol.declaration and symbol.name == name]
        if not matches:
            return None
        matches.sort(key=lambda symbol: (symbol.uri != uri, symbol.uri, symbol.line, symbol.start))
        return matches[0].location()

    def references(self, uri: str, position: dict, *, include_declaration: bool = True) -> list[dict]:
        """Return exact identifier references across all indexed sources."""
        name = self._name_at(uri, position)
        if name is None:
            return []
        return [symbol.location()
                for _source_uri, _text, symbols in self._all_sources()
                for symbol in symbols
                if symbol.name == name and (include_declaration or not symbol.declaration)]

    def workspace_symbols(self, query: str = "") -> list[dict]:
        """Search declared workspace symbols by case-insensitive substring."""
        if not isinstance(query, str):
            raise ValueError("workspace symbol query must be a string")
        needle = query.casefold()
        results = []
        for _uri, _text, symbols in self._all_sources():
            for symbol in symbols:
                if symbol.declaration and needle in symbol.name.casefold():
                    results.append({
                        "name": symbol.name,
                        "kind": symbol.kind,
                        "location": symbol.location(),
                    })
        results.sort(key=lambda item: (item["name"].casefold(), item["location"]["uri"],
                                       item["location"]["range"]["start"]["line"]))
        return results[:MAX_SYMBOL_RESULTS]

    def _name_at(self, uri: str, position: dict) -> str | None:
        source = self.documents.get(uri)
        if source is None:
            source = self._read_workspace_uri(uri)
        if source is None:
            return None
        line, character = _position(position)
        tokens, _symbols = self._index(uri, source)
        for token in tokens:
            if token.kind != "IDENT" or token.span.line - 1 != line:
                continue
            start = _utf16_len(source.splitlines()[line][:token.span.col - 1]) if line < len(source.splitlines()) else 0
            end = start + _utf16_len(token.lexeme)
            if start <= character < end:
                return token.lexeme
        return None

    def _all_sources(self):
        seen: set[str] = set()
        for uri in sorted(self.documents):
            seen.add(uri)
            text = self.documents[uri]
            tokens, symbols = self._index(uri, text)
            yield uri, text, symbols
        file_count = 0
        total_bytes = 0
        visited: set[Path] = set()
        for root in self.workspace_roots:
            for directory, names, files in os.walk(root):
                names[:] = sorted(name for name in names if name not in _SKIP_DIRS)
                current = Path(directory)
                try:
                    real_dir = current.resolve()
                except (OSError, RuntimeError):
                    names[:] = []
                    continue
                if real_dir in visited:
                    names[:] = []
                    continue
                visited.add(real_dir)
                for filename in sorted(files):
                    if not filename.lower().endswith(".wh"):
                        continue
                    path = current / filename
                    try:
                        resolved = path.resolve()
                        stat = resolved.stat()
                        if (not resolved.is_file() or stat.st_size > MAX_FILE_BYTES
                                or resolved in visited):
                            continue
                        uri = resolved.as_uri()
                        if uri in seen:
                            continue
                        if file_count >= MAX_WORKSPACE_FILES or total_bytes + stat.st_size > MAX_WORKSPACE_BYTES:
                            return
                        text = resolved.read_text(encoding="utf-8")
                    except (OSError, UnicodeError, RuntimeError, ValueError):
                        continue
                    visited.add(resolved)
                    seen.add(uri)
                    file_count += 1
                    total_bytes += stat.st_size
                    _tokens, symbols = self._index(uri, text)
                    yield uri, text, symbols

    def _read_workspace_uri(self, uri: str) -> str | None:
        path = uri_to_path(uri)
        if path is None or path.suffix.lower() != ".wh":
            return None
        try:
            resolved = path.resolve()
            if not any(resolved == root or root in resolved.parents for root in self.workspace_roots):
                return None
            if resolved.stat().st_size > MAX_FILE_BYTES:
                return None
            return resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeError, RuntimeError):
            return None

    def _index(self, uri: str, source: str) -> tuple[list[Token], list[Symbol]]:
        # In-memory documents are invalidated on every change; disk files use
        # mtime and size, while source equality guards rare timestamp races.
        path = uri_to_path(uri)
        fingerprint: object = source
        if uri not in self.documents and path is not None:
            try:
                stat = path.stat()
                fingerprint = (stat.st_mtime_ns, stat.st_size, source)
            except OSError:
                pass
        cached = self._cache.get(uri)
        if cached and cached[0] == fingerprint:
            return cached[1], cached[2]
        try:
            tokens = tokenize(source)
        except (LexerError, ValueError, RecursionError):
            tokens = []
        symbols: list[Symbol] = []
        source_lines = source.splitlines()
        parameter_indices: set[int] = set()
        for header_index, candidate in enumerate(tokens):
            if candidate.lexeme not in ("fn", "fun"):
                continue
            open_index = header_index + 2
            while open_index < len(tokens) and tokens[open_index].kind in ("IDENT", "KEYWORD"):
                open_index += 1
            if open_index >= len(tokens) or tokens[open_index].kind != "(":
                continue
            depth = 0
            for parameter_index in range(open_index, len(tokens)):
                current = tokens[parameter_index]
                if current.kind == "(":
                    depth += 1
                elif current.kind == ")":
                    depth -= 1
                    if depth == 0:
                        break
                elif (current.kind == "IDENT" and parameter_index > open_index
                      and tokens[parameter_index - 1].kind in ("(", ",")):
                    parameter_indices.add(parameter_index)
        previous: Token | None = None
        for token_index, token in enumerate(tokens):
            if token.kind == "IDENT":
                is_declaration = ((previous is not None and previous.lexeme in _DECLARATIONS)
                                  or token_index in parameter_indices
                                  or (token_index + 1 < len(tokens)
                                      and tokens[token_index + 1].kind in _ASSIGNMENTS
                                      and (previous is None or previous.kind != ".")))
                kind = _DECLARATIONS.get(previous.lexeme, 13) if is_declaration else 13
                line_index = token.span.line - 1
                line_text = source_lines[line_index] if line_index < len(source_lines) else ""
                char_start = token.span.col - 1
                start = _utf16_len(line_text[:char_start])
                end = start + _utf16_len(token.lexeme)
                symbols.append(Symbol(token.lexeme, kind, uri, line_index, start, end, is_declaration))
            if token.kind not in ("NEWLINE", "INDENT", "DEDENT", "EOF"):
                previous = token
        self._cache[uri] = (fingerprint, tokens, symbols)
        return tokens, symbols


def uri_to_path(uri: str) -> Path | None:
    """Convert a local file URI to a path; reject other URI schemes."""
    try:
        parsed = urlsplit(uri)
    except (TypeError, ValueError):
        return None
    if parsed.scheme.lower() != "file":
        return None
    raw = unquote(parsed.path)
    if os.name == "nt":
        if parsed.netloc:
            raw = f"//{parsed.netloc}{raw}"
        if re.match(r"^/[A-Za-z]:/", raw):
            raw = raw[1:]
    elif parsed.netloc:
        raw = f"//{parsed.netloc}{raw}"
    return Path(raw)


def _position(value: dict) -> tuple[int, int]:
    if not isinstance(value, dict):
        return -1, -1
    line, character = value.get("line"), value.get("character")
    if type(line) is not int or type(character) is not int or line < 0 or character < 0:
        return -1, -1
    return line, character


def _utf16_len(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def main() -> int:
    source = "fn greet(name: String):\n    print(name)\n"
    index = NavigationIndex()
    index.update_document("file:///demo.wh", source)
    definition = index.definition("file:///demo.wh", {"line": 1, "character": 10})
    refs = index.references("file:///demo.wh", {"line": 1, "character": 10})
    symbols = index.workspace_symbols("greet")
    if not definition or len(refs) != 2 or len(symbols) != 1:
        return 1
    print("WHISP_609_LSP_NAV_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
