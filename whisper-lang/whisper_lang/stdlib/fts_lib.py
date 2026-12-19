"""WHISP-437: std.fts - local full-text search engine (SQLite FTS5).

A thin, honest wrapper over SQLite's FTS5 virtual table: documents
live in a regular ``docs`` table and are mirrored into an FTS5 index
(in the same transaction) for BM25-ranked MATCH queries with
snippets:

>>> idx = FullTextIndex("notes.db")
... idx.put("n1", {"title": "Deque notes", "body": "append is O(1) amortized"})
... [h.id for h in idx.search("append")]
['n1']

Search uses real FTS5 semantics: bare terms are implicit AND,
``"quoted phrases"`` match adjacent tokens, ``OR``/``NEAR`` and
column filters (``title:deque``) work, and results are ordered by
the FTS5 ``bm25()`` rank (best first).  ``simple_query`` escapes
arbitrary user text into a safe AND-of-terms query.  Malformed FTS5
syntax raises :class:`FtsError` instead of leaking sqlite errors.
Requires an FTS5-enabled sqlite3 (standard in CPython 3.11+).
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

__all__ = ["FullTextIndex", "SearchHit", "FtsError"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class FtsError(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchHit:
    id: str
    doc: dict
    rank: float      # FTS5 bm25() value; lower (more negative) is better
    snippet: str = ""


class FullTextIndex:
    """FTS5-backed full-text index over named text columns."""

    def __init__(self, path: Union[str, Path] = ":memory:",
                 columns=("title", "body")):
        cols = tuple(columns)
        if not cols or any(not _IDENT_RE.match(c) for c in cols):
            raise FtsError(f"invalid FTS column names: {columns!r}")
        if "doc_id" in cols:
            raise FtsError("'doc_id' is a reserved column name")
        self._path = str(path)
        self._columns = cols
        try:
            self._conn = sqlite3.connect(self._path)
        except sqlite3.Error as exc:
            raise FtsError(f"cannot open FTS index at {path!r}: {exc}") from exc
        self._closed = False
        col_defs = ", ".join(f'"{c}" TEXT' for c in cols)
        fts_defs = ", ".join(['"doc_id" UNINDEXED'] + [f'"{c}"' for c in cols])
        try:
            with self._conn:
                self._conn.execute(
                    f'CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, {col_defs})')
                self._conn.execute(
                    f'CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5({fts_defs})')
        except sqlite3.Error as exc:
            raise FtsError(
                f"FTS5 unavailable or schema failed ({exc}); "
                "this build of sqlite3 may lack FTS5") from exc

    # -- lifecycle --
    def _check_open(self):
        if self._closed:
            raise FtsError("FTS index is closed")

    def close(self):
        if not self._closed:
            self._conn.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def columns(self) -> tuple:
        return self._columns

    def __len__(self) -> int:
        self._check_open()
        return self._conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]

    def __contains__(self, doc_id: str) -> bool:
        return self.get(doc_id) is not None

    def ids(self) -> list:
        self._check_open()
        return [r[0] for r in self._conn.execute("SELECT id FROM docs ORDER BY id")]

    # -- CRUD --
    def put(self, doc_id: str, doc: dict) -> dict:
        """Insert or replace a document (values coerced to text)."""
        self._check_open()
        if not isinstance(doc_id, str) or not doc_id:
            raise FtsError(f"doc id must be a non-empty string, got {doc_id!r}")
        if not isinstance(doc, dict):
            raise FtsError(f"document must be a dict, got {type(doc).__name__}")
        unknown = set(doc) - set(self._columns)
        if unknown:
            raise FtsError(
                f"unknown column(s) {sorted(unknown)}; index columns are {list(self._columns)}")
        values = {c: "" if doc.get(c) is None else str(doc.get(c)) for c in self._columns}
        col_names = ", ".join(f'"{c}"' for c in self._columns)
        placeholders = ", ".join("?" for _ in self._columns)
        with self._conn:
            self._conn.execute("DELETE FROM fts WHERE doc_id = ?", (doc_id,))
            self._conn.execute(
                f"INSERT OR REPLACE INTO docs(id, {col_names}) VALUES (?, {placeholders})",
                (doc_id, *[values[c] for c in self._columns]))
            self._conn.execute(
                f"INSERT INTO fts(doc_id, {col_names}) VALUES (?, {placeholders})",
                (doc_id, *[values[c] for c in self._columns]))
        return dict(values)

    def add(self, doc_id: str, doc: dict) -> dict:
        return self.put(doc_id, doc)

    def get(self, doc_id: str) -> Optional[dict]:
        self._check_open()
        row = self._conn.execute(
            "SELECT * FROM docs WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            return None
        cols = [d[0] for d in self._conn.execute("SELECT * FROM docs LIMIT 0").description]
        return dict(zip(cols, row))

    def delete(self, doc_id: str) -> bool:
        self._check_open()
        with self._conn:
            cur = self._conn.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
            self._conn.execute("DELETE FROM fts WHERE doc_id = ?", (doc_id,))
        return cur.rowcount > 0

    def rebuild(self) -> None:
        """Rebuild the FTS index from its shadow tables (FTS5 maintenance)."""
        self._check_open()
        with self._conn:
            self._conn.execute("INSERT INTO fts(fts) VALUES('rebuild')")

    # -- search --
    @staticmethod
    def simple_query(text: str) -> str:
        """Escape arbitrary user text into a safe FTS5 AND query."""
        terms = re.findall(r"[A-Za-z0-9_]+", text.lower())
        if not terms:
            raise FtsError(f"query {text!r} contains no searchable terms")
        return " ".join(f'"{t}"' for t in terms)

    def search(self, query: str, limit: int = 10, snippet_col: int = 0) -> list:
        """FTS5 MATCH search, bm25-ranked best-first.

        ``query`` is raw FTS5 syntax (terms, "phrases", OR, NEAR,
        column filters).  ``snippet_col`` picks which text column the
        snippet is taken from (0 = first indexed column).
        """
        self._check_open()
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if not 0 <= snippet_col < len(self._columns):
            raise ValueError(
                f"snippet_col must be in [0, {len(self._columns)}), got {snippet_col}")
        fts_col = snippet_col + 1  # doc_id is FTS column 0
        col_names = ", ".join(f'd."{c}"' for c in self._columns)
        try:
            rows = self._conn.execute(
                f"SELECT f.doc_id, f.rank, "
                f"snippet(f.fts, {fts_col}, '<mark>', '</mark>', '...', 16), {col_names} "
                f"FROM fts f JOIN docs d ON d.id = f.doc_id "
                f"WHERE fts MATCH ? ORDER BY f.rank ASC LIMIT ?",
                (query, limit)).fetchall()
        except sqlite3.Error as exc:
            raise FtsError(f"bad FTS5 query {query!r}: {exc}") from exc
        hits = []
        for row in rows:
            doc = dict(zip(self._columns, row[3:]))
            hits.append(SearchHit(row[0], doc, float(row[1]), row[2] or ""))
        return hits

    def search_text(self, text: str, limit: int = 10) -> list:
        """Safe AND-of-terms search over arbitrary user input."""
        return self.search(self.simple_query(text), limit=limit)
