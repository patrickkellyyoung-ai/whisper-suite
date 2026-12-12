"""APEX-052: AST & regex symbol indexer.

Indexes classes, functions, methods, imports, and their line numbers
across Python (real ``ast``), JavaScript/TypeScript, and Rust (regex
extractors) into a SQLite database, then answers exact ``file:line``
symbol lookups an agent can jump to before editing:

* Python: ``ast`` walk captures classes, functions, methods (with their
  enclosing class as ``parent``), async defs, and imports, each with a
  precise 1-based line number.
* JS/TS: regex extractors for ``class``/``function``/``const``/``import``
  plus methods (a function-like inside a class body, tracked by brace
  depth).
* Rust: ``struct``/``enum``/``trait``/``fn``/``mod``/``use``/``const``
  extractors, with methods inside ``impl`` blocks attributed to the impl
  target as ``parent``.

Everything is stored in SQLite (``symbols`` table) so lookups are fast
and the index survives across runs. Unparseable files are recorded in
``errors`` and never crash the build.

The module is stdlib-only at import (the sealed-runner smoke runs under
the system Python, which has no third-party packages).
"""
from __future__ import annotations

import ast
import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = frozenset({
    "target", "venv", ".venv", "node_modules", ".git", "__pycache__", ".pytest_cache",
})

LANG_BY_SUFFIX = {
    ".py": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".rs": "rust",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY,
    file TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    line INTEGER NOT NULL,
    col INTEGER NOT NULL DEFAULT 0,
    parent TEXT,
    language TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file);
CREATE INDEX IF NOT EXISTS idx_symbols_file_line ON symbols(file, line);
"""


class SymbolIndexError(ValueError):
    """Invalid symbol-index operation (unknown file, bad lookup)."""


@dataclass
class Symbol:
    """A single indexed symbol with its exact source location."""

    file: str
    name: str
    kind: str
    line: int
    col: int = 0
    parent: str | None = None
    language: str = ""

    def to_dict(self) -> dict:
        return {
            "file": self.file, "name": self.name, "kind": self.kind,
            "line": self.line, "col": self.col, "parent": self.parent,
            "language": self.language,
        }


class SymbolIndex:
    """SQLite-backed symbol index with exact file:line lookups."""

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.executescript(_SCHEMA)
        self.errors: dict[str, str] = {}

    # -- construction ---------------------------------------------------------
    @classmethod
    def build(cls, root: str | Path, *, db_path: str | Path = ":memory:") -> "SymbolIndex":
        """Index every supported source file under `root` into a fresh index."""
        idx = cls(db_path)
        root = Path(root)
        if not root.is_dir():
            idx.errors[str(root)] = "index root is not a directory"
            return idx
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                continue
            lang = LANG_BY_SUFFIX.get(path.suffix.lower())
            if lang is None:
                continue
            try:
                if lang == "python":
                    idx._index_python(path, rel)
                elif lang == "rust":
                    idx._index_rust(path, rel)
                else:
                    idx._index_js_ts(path, rel, lang)
            except Exception as exc:  # noqa: BLE001 - recorded, never raised
                idx.errors[rel] = f"{type(exc).__name__}: {exc}"
        return idx

    def _add(self, file: str, name: str, kind: str, line: int, *,
             col: int = 0, parent: str | None = None, language: str = "") -> None:
        self._conn.execute(
            "INSERT INTO symbols (file, name, kind, line, col, parent, language) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (file, name, kind, int(line), int(col), parent, language),
        )

    # -- Python (real AST) ------------------------------------------------------
    def _index_python(self, path: Path, rel: str) -> None:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError as exc:
            self.errors[rel] = f"SyntaxError: {exc.msg} (line {exc.lineno})"
            return
        self._walk_python(tree, rel, class_stack=[])

    def _walk_python(self, node: ast.AST, rel: str, *, class_stack: list[str]) -> None:
        """Recursive walk carrying the enclosing-class stack for methods."""
        if isinstance(node, ast.ClassDef):
            self._add(rel, node.name, "class", node.lineno, col=node.col_offset,
                      language="python")
            class_stack = [*class_stack, node.name]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            parent = class_stack[-1] if class_stack else None
            kind = "method" if parent else "function"
            self._add(rel, node.name, kind, node.lineno, col=node.col_offset,
                      parent=parent, language="python")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                self._add(rel, alias.asname or alias.name.split(".")[0],
                          "import", node.lineno, col=node.col_offset,
                          language="python")
            return
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                self._add(rel, alias.asname or alias.name, "import",
                          node.lineno, col=node.col_offset, language="python")
            return
        for child in ast.iter_child_nodes(node):
            self._walk_python(child, rel, class_stack=class_stack)

    # -- Rust (regex) ------------------------------------------------------------
    _RUST_PATTERNS = [
        (r"(?m)^\s*(?:pub\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)", "struct"),
        (r"(?m)^\s*(?:pub\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)", "enum"),
        (r"(?m)^\s*(?:pub\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)", "trait"),
        (r"(?m)^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)", "fn"),
        (r"(?m)^\s*(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", "mod"),
        (r"(?m)^\s*(?:pub\s+)?use\s+([A-Za-z_][A-Za-z0-9_:]*)", "use"),
        (r"(?m)^\s*(?:pub\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*:", "const"),
    ]

    def _index_rust(self, path: Path, rel: str) -> None:
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        # Track impl blocks so methods get the impl target as parent.
        impl_stack: list[str] = []
        depth = 0
        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            # impl Target { ... }  (also impl Trait for Target)
            m = re.match(r"^(?:pub\s+)?impl(?:\s*<[^>]*>)?\s+(?:[A-Za-z_][\w:]*\s+for\s+)?([A-Za-z_][\w:]*)", stripped)
            if m and "{" in line:
                impl_stack.append(m.group(1))
            for pat, kind in self._RUST_PATTERNS:
                for mm in re.finditer(pat, line):
                    name = mm.group(1)
                    if kind != "use":
                        name = name.split("::")[0]
                    parent = impl_stack[-1] if (impl_stack and kind == "fn") else None
                    self._add(rel, name, kind, i, col=mm.start(), parent=parent,
                              language="rust")
            depth += line.count("{") - line.count("}")
            if depth < 0:
                depth = 0
            if impl_stack and depth < len(impl_stack):
                impl_stack = impl_stack[: max(0, depth)]

    # -- JS/TS (regex) -------------------------------------------------------------
    _JS_PATTERNS = [
        (r"\bclass\s+([A-Za-z_$][\w$]*)", "class"),
        (r"\bfunction\s+([A-Za-z_$][\w$]*)", "function"),
        (r"\bconst\s+([A-Za-z_$][\w$]*)\s*=", "const"),
        (r"\blet\s+([A-Za-z_$][\w$]*)\s*=", "let"),
        (r"\bvar\s+([A-Za-z_$][\w$]*)\s*=", "var"),
        (r"\bimport\s+([A-Za-z_$][\w$]*)", "import"),
        (r"\bimport\s*\{([^}]*)\}\s*from", "import"),
        (r"\bfrom\s+['\"]([^'\"]+)['\"]", "import"),
    ]

    def _index_js_ts(self, path: Path, rel: str, lang: str) -> None:
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        class_stack: list[str] = []
        depth = 0
        for i, line in enumerate(lines, start=1):
            stripped = line.strip()
            m = re.search(r"\bclass\s+([A-Za-z_$][\w$]*)", stripped)
            if m and "{" in line:
                class_stack.append(m.group(1))
            # Methods: name(params) { inside a class body.
            if class_stack:
                mm = re.match(r"^(?:async\s+|static\s+|get\s+|set\s+)*([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{", stripped)
                if mm and mm.group(1) not in ("if", "for", "while", "switch", "catch", "function"):
                    self._add(rel, mm.group(1), "method", i, col=stripped.find(mm.group(1)),
                              parent=class_stack[-1], language=lang)
            for pat, kind in self._JS_PATTERNS:
                for mm in re.finditer(pat, line):
                    name = mm.group(1).strip()
                    if not name or name in ("from",):
                        continue
                    self._add(rel, name, kind, i, col=mm.start(), language=lang)
            depth += line.count("{") - line.count("}")
            if depth < 0:
                depth = 0
            if class_stack and depth < len(class_stack):
                class_stack = class_stack[: max(0, depth)]

    # -- queries -------------------------------------------------------------------
    def lookup(self, name: str) -> list[Symbol]:
        """All symbols named `name`, sorted by file then line."""
        rows = self._conn.execute(
            "SELECT file, name, kind, line, col, parent, language FROM symbols "
            "WHERE name = ? ORDER BY file, line", (name,)).fetchall()
        return [Symbol(*r) for r in rows]

    def symbols_in(self, rel: str) -> list[Symbol]:
        """Every symbol in one file, sorted by line."""
        rel = Path(rel).as_posix()
        rows = self._conn.execute(
            "SELECT file, name, kind, line, col, parent, language FROM symbols "
            "WHERE file = ? ORDER BY line, col", (rel,)).fetchall()
        return [Symbol(*r) for r in rows]

    def resolve(self, name: str) -> str | None:
        """First exact ``file:line`` for `name`, or None if not indexed."""
        rows = self.lookup(name)
        if not rows:
            return None
        s = rows[0]
        return f"{s.file}:{s.line}"

    def kinds(self, rel: str) -> dict[str, list[Symbol]]:
        out: dict[str, list[Symbol]] = {}
        for s in self.symbols_in(rel):
            out.setdefault(s.kind, []).append(s)
        return out

    def stats(self) -> dict:
        total = self._conn.execute("SELECT COUNT(*) FROM symbols").fetchone()[0]
        files = self._conn.execute("SELECT COUNT(DISTINCT file) FROM symbols").fetchone()[0]
        by_kind = dict(self._conn.execute(
            "SELECT kind, COUNT(*) FROM symbols GROUP BY kind ORDER BY 2 DESC").fetchall())
        return {
            "symbols": total, "files": files, "by_kind": by_kind,
            "errors": len(self.errors),
        }

    def to_dict(self) -> dict:
        return {
            "stats": self.stats(),
            "errors": dict(sorted(self.errors.items())),
            "symbols": [s.to_dict() for s in self.all_symbols()],
        }

    def all_symbols(self) -> list[Symbol]:
        rows = self._conn.execute(
            "SELECT file, name, kind, line, col, parent, language FROM symbols "
            "ORDER BY file, line").fetchall()
        return [Symbol(*r) for r in rows]

    def close(self) -> None:
        self._conn.close()


def index_repository(root: str | Path, *, db_path: str | Path = ":memory:") -> SymbolIndex:
    """Convenience wrapper: build a SymbolIndex over `root`."""
    return SymbolIndex.build(root, db_path=db_path)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = argv[0] if argv else "."
    idx = SymbolIndex.build(root)
    print(json.dumps(idx.to_dict(), indent=2))
    idx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SKIP_DIRS",
    "LANG_BY_SUFFIX",
    "Symbol",
    "SymbolIndex",
    "SymbolIndexError",
    "index_repository",
]
