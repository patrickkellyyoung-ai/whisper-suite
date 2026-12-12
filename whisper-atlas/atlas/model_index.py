"""Searchable discovered-model index (ATLAS-031).

Scans directories for model weight files, persists an index in its own SQLite
database, supports multi-field filtering, and rebuilds deterministically.

Guarantees:
  * Model files are only ever stat()'d and never opened for writing.
  * The index database is a separate file. Deleting it never touches models.
  * rebuild() is deterministic: the same tree yields byte-identical index rows,
    because rows are sorted by path and no timestamps are stored.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

WEIGHT_FORMATS = {".gguf": "gguf", ".safetensors": "safetensors"}


@dataclass(frozen=True)
class IndexedModel:
    path: str
    name: str
    model_format: str
    size_bytes: int
    mtime_ns: int


def _discover(roots: Iterable[os.PathLike | str]) -> List[IndexedModel]:
    found: dict[str, IndexedModel] = {}
    for root in roots:
        root_path = Path(root)
        if not root_path.is_dir():
            raise NotADirectoryError(f"not a directory: {root}")
        for p in root_path.rglob("*"):
            fmt = WEIGHT_FORMATS.get(p.suffix.lower())
            if fmt is None or not p.is_file():
                continue
            st = p.stat()  # stat only; the model file is never opened
            canon = str(p.resolve())
            found[canon] = IndexedModel(canon, p.name, fmt, st.st_size, st.st_mtime_ns)
    return [found[k] for k in sorted(found)]


class ModelIndex:
    def __init__(self, db_path: os.PathLike | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS discovered_models (
                    path TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    model_format TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL
                )
                """
            )
            con.execute("CREATE INDEX IF NOT EXISTS idx_fmt ON discovered_models(model_format)")
            con.execute("CREATE INDEX IF NOT EXISTS idx_name ON discovered_models(name)")

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def rebuild(self, roots: Sequence[os.PathLike | str]) -> int:
        """Replace the index contents with a fresh scan of roots. Returns row count."""
        models = _discover(roots)
        with closing(self._connect()) as con, con:
            con.execute("DELETE FROM discovered_models")
            con.executemany(
                "INSERT INTO discovered_models (path, name, model_format, size_bytes, mtime_ns) "
                "VALUES (?, ?, ?, ?, ?)",
                [(m.path, m.name, m.model_format, m.size_bytes, m.mtime_ns) for m in models],
            )
        return len(models)

    def search(
        self,
        model_format: Optional[str] = None,
        name_contains: Optional[str] = None,
        min_bytes: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> List[IndexedModel]:
        clauses, params = [], []
        if model_format is not None:
            clauses.append("model_format = ?")
            params.append(model_format)
        if name_contains is not None:
            clauses.append("LOWER(name) LIKE ?")
            params.append(f"%{name_contains.lower()}%")
        if min_bytes is not None:
            clauses.append("size_bytes >= ?")
            params.append(int(min_bytes))
        if max_bytes is not None:
            clauses.append("size_bytes <= ?")
            params.append(int(max_bytes))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(self._connect()) as con:
            rows = con.execute(
                f"SELECT path, name, model_format, size_bytes, mtime_ns "
                f"FROM discovered_models {where} ORDER BY path",
                params,
            ).fetchall()
        return [IndexedModel(r["path"], r["name"], r["model_format"], r["size_bytes"], r["mtime_ns"])
                for r in rows]

    def dump(self) -> List[IndexedModel]:
        return self.search()

    def delete_index(self) -> None:
        """Remove the index database file. Model files on disk are not touched."""
        if self.db_path.exists():
            self.db_path.unlink()
