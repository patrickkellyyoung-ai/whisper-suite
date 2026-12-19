"""WHISP-441: std.docstore - local JSON document DB with secondary indexes.

Documents are JSON objects stored by string id in a SQLite-backed
store (a file path persists; ``":memory:"`` is ephemeral).  Secondary
indexes map ``(field path, scalar value) -> doc ids`` and are
maintained transactionally on every put/update/delete:

>>> store = DocStore("app.db")
... store.create_index("address.city")
... store.put("u1", {"name": "Ada", "address": {"city": "Paris"}})
... store.find("address.city", "Paris")
[{'name': 'Ada', ...}]

Field paths support nesting (``a.b.c``) and list-valued fields (every
scalar element is indexed, so ``find("tags", "db")`` matches any doc
whose ``tags`` list contains ``"db"``).  ``find`` uses the index when
one exists for the field and a full scan otherwise - results are
identical either way (asserted in the acceptance tests).  Numeric
fields can be range-queried with :meth:`DocStore.find_range`.
String/number/boolean values index distinctly (``True`` is not ``1``).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Optional, Union

__all__ = ["DocStore", "DocStoreError"]


class DocStoreError(RuntimeError):
    pass


def _extract(doc: dict, path: str) -> list:
    """All scalar values at a dotted path (lists fan out)."""
    parts = path.split(".")
    current = [doc]
    for part in parts:
        nxt = []
        for node in current:
            if isinstance(node, dict) and part in node:
                nxt.append(node[part])
        current = nxt
        if not current:
            return []
    out: list = []
    stack = list(current)
    while stack:
        v = stack.pop()
        if isinstance(v, list):
            stack.extend(v)
        elif isinstance(v, (str, int, float, bool)) and not isinstance(v, type(None)):
            out.append(v)
    return out


def _typed(value):
    """(sval, nval) index encoding; bool stays distinct from numbers."""
    if isinstance(value, bool):
        return ("b:true" if value else "b:false", None)
    if isinstance(value, (int, float)):
        return (None, float(value))
    return (f"s:{value}", None)


class DocStore:
    def __init__(self, path: Union[str, Path] = ":memory:"):
        self._path = str(path)
        try:
            self._conn = sqlite3.connect(self._path)
        except sqlite3.Error as exc:
            raise DocStoreError(f"cannot open docstore at {path!r}: {exc}") from exc
        self._closed = False
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS idx_entries "
                "(field TEXT NOT NULL, doc_id TEXT NOT NULL, "
                " sval TEXT, nval REAL, PRIMARY KEY (field, doc_id, sval, nval))")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_field_sval ON idx_entries(field, sval)")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_field_nval ON idx_entries(field, nval)")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    # -- guards / lifecycle --
    def _check_open(self):
        if self._closed:
            raise DocStoreError("docstore is closed")

    def close(self):
        if not self._closed:
            self._conn.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __len__(self) -> int:
        self._check_open()
        return self._conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]

    def __contains__(self, doc_id: str) -> bool:
        self._check_open()
        return self._one(doc_id) is not None

    def _one(self, doc_id: str):
        row = self._conn.execute(
            "SELECT body FROM docs WHERE id = ?", (doc_id,)).fetchone()
        return None if row is None else json.loads(row[0])

    def ids(self) -> list:
        self._check_open()
        return [r[0] for r in self._conn.execute("SELECT id FROM docs ORDER BY id")]

    def all(self) -> list:
        self._check_open()
        return [json.loads(r[0]) for r in
                self._conn.execute("SELECT body FROM docs ORDER BY id")]

    # -- validation --
    @staticmethod
    def _validate_id(doc_id):
        if not isinstance(doc_id, str) or not doc_id:
            raise DocStoreError(f"doc id must be a non-empty string, got {doc_id!r}")

    @staticmethod
    def _validate_doc(doc) -> dict:
        if not isinstance(doc, dict):
            raise DocStoreError(f"document must be a JSON object (dict), got {type(doc).__name__}")
        try:
            text = json.dumps(doc)
        except (TypeError, ValueError) as exc:
            raise DocStoreError(f"document is not JSON-serializable: {exc}") from exc
        return json.loads(text)  # normalized copy (tuples -> lists, etc.)

    # -- indexes --
    def indexes(self) -> list:
        self._check_open()
        rows = self._conn.execute(
            "SELECT value FROM meta WHERE key LIKE 'index:%' ORDER BY value").fetchall()
        return [r[0] for r in rows]

    def _index_doc(self, doc_id: str, doc: dict, fields: list):
        for field_name in fields:
            seen = set()
            for value in _extract(doc, field_name):
                sval, nval = _typed(value)
                key = (sval, nval)
                if key in seen:
                    continue
                seen.add(key)
                self._conn.execute(
                    "INSERT OR IGNORE INTO idx_entries(field, doc_id, sval, nval) "
                    "VALUES (?, ?, ?, ?)", (field_name, doc_id, sval, nval))

    def create_index(self, field: str) -> None:
        self._check_open()
        if field in self.indexes():
            return
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('index:' || ?, ?)",
                (field, field))
            for doc_id, body in self._conn.execute("SELECT id, body FROM docs"):
                self._index_doc(doc_id, json.loads(body), [field])

    def drop_index(self, field: str) -> bool:
        self._check_open()
        existed = field in self.indexes()
        with self._conn:
            self._conn.execute("DELETE FROM meta WHERE value = ? AND key LIKE 'index:%'",
                               (field,))
            self._conn.execute("DELETE FROM idx_entries WHERE field = ?", (field,))
        return existed

    def index_entry_count(self, field: str) -> int:
        self._check_open()
        return self._conn.execute(
            "SELECT COUNT(*) FROM idx_entries WHERE field = ?", (field,)).fetchone()[0]

    # -- CRUD --
    def put(self, doc_id: str, doc: dict) -> dict:
        """Insert or replace a document. Returns the stored copy."""
        self._check_open()
        self._validate_id(doc_id)
        stored = self._validate_doc(doc)
        fields = self.indexes()
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO docs(id, body) VALUES (?, ?)",
                (doc_id, json.dumps(stored)))
            self._conn.execute("DELETE FROM idx_entries WHERE doc_id = ?", (doc_id,))
            self._index_doc(doc_id, stored, fields)
        return stored

    def get(self, doc_id: str) -> Optional[dict]:
        self._check_open()
        self._validate_id(doc_id)
        return self._one(doc_id)

    def update(self, doc_id: str, patch: dict) -> dict:
        """Shallow-merge patch into an existing doc; returns updated doc."""
        self._check_open()
        self._validate_id(doc_id)
        patch = self._validate_doc(patch)
        current = self._one(doc_id)
        if current is None:
            raise DocStoreError(f"cannot update missing doc {doc_id!r}")
        merged = {**current, **patch}
        return self.put(doc_id, merged)

    def delete(self, doc_id: str) -> bool:
        self._check_open()
        self._validate_id(doc_id)
        with self._conn:
            cur = self._conn.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
            self._conn.execute("DELETE FROM idx_entries WHERE doc_id = ?", (doc_id,))
        return cur.rowcount > 0

    # -- queries --
    def _scan(self, predicate) -> list:
        return [d for d in self.all() if predicate(d)]

    def find(self, field: str, value) -> list:
        """Docs whose `field` equals `value` (list fields: contains)."""
        self._check_open()
        if field in self.indexes():
            sval, nval = _typed(value)
            if nval is not None:
                rows = self._conn.execute(
                    "SELECT d.body FROM idx_entries e JOIN docs d ON d.id = e.doc_id "
                    "WHERE e.field = ? AND e.nval = ? ORDER BY e.doc_id", (field, nval))
            else:
                rows = self._conn.execute(
                    "SELECT d.body FROM idx_entries e JOIN docs d ON d.id = e.doc_id "
                    "WHERE e.field = ? AND e.sval = ? ORDER BY e.doc_id", (field, sval))
            return [json.loads(r[0]) for r in rows]
        target = value
        return self._scan(lambda d: any(_typed(v) == _typed(target)
                                        or (isinstance(v, float) and isinstance(target, (int, float))
                                            and not isinstance(target, bool) and float(v) == float(target))
                                        for v in _extract(d, field)))

    def find_all(self, conditions: dict) -> list:
        """Conjunction of equality conditions {field: value}."""
        self._check_open()
        result = None
        for field_name, value in conditions.items():
            hits = {json.dumps(d, sort_keys=True) for d in self.find(field_name, value)}
            result = hits if result is None else result & hits
        docs = {json.dumps(d, sort_keys=True): d for d in self.all()}
        if result is None:
            return self.all()
        return [docs[k] for k in sorted(result)]

    def find_range(self, field: str, lo=None, hi=None) -> list:
        """Numeric range query on `field` (inclusive bounds)."""
        self._check_open()
        if field in self.indexes():
            sql = ("SELECT d.body FROM idx_entries e JOIN docs d ON d.id = e.doc_id "
                   "WHERE e.field = ? AND e.nval IS NOT NULL")
            params: list = [field]
            if lo is not None:
                sql += " AND e.nval >= ?"
                params.append(float(lo))
            if hi is not None:
                sql += " AND e.nval <= ?"
                params.append(float(hi))
            sql += " ORDER BY e.nval, e.doc_id"
            return [json.loads(r[0]) for r in self._conn.execute(sql, params)]

        def pred(d):
            for v in _extract(d, field):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                if lo is not None and v < lo:
                    continue
                if hi is not None and v > hi:
                    continue
                return True
            return False

        return self._scan(pred)

    def query(self, predicate) -> list:
        """Full-scan query with a Python predicate over doc dicts."""
        self._check_open()
        if not callable(predicate):
            raise DocStoreError("query predicate must be callable")
        return self._scan(predicate)
