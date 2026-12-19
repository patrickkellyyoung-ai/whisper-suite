"""Persist and search session titles, tags, pins, and logical folders."""
from __future__ import annotations

import json
import sqlite3
import unicodedata
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SessionEntry:
    id: str
    title: str
    folder: str = ""
    tags: tuple[str, ...] = ()
    pinned: bool = False


def _key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _folder(path: str) -> str:
    segments = [part.strip() for part in path.split("/")]
    if path and any(not part or part in {".", ".."} or "\\" in part for part in segments):
        raise ValueError("Folder must be a slash-separated logical name without empty or dot segments")
    return "/".join(segments)


class SessionDirectory:
    def __init__(self, path: Path) -> None:
        self.path = path
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS apex_session_directory (
                    id TEXT PRIMARY KEY NOT NULL,
                    title TEXT NOT NULL, folder TEXT NOT NULL, tags TEXT NOT NULL,
                    pinned INTEGER NOT NULL CHECK (pinned IN (0, 1))
                )
            """)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def save(
        self, session_id: str, title: str, *, folder: str = "",
        tags: Iterable[str] = (), pinned: bool = False,
    ) -> SessionEntry:
        if not session_id.strip() or not title.strip():
            raise ValueError("Session ID and title are required")
        if isinstance(tags, str):
            raise ValueError("Pass tags as an iterable of separate names")
        unique = tuple(dict.fromkeys(filter(None, map(_key, tags))))
        entry = SessionEntry(session_id, title.strip(), _folder(folder), unique, bool(pinned))
        with self._connect() as db:
            db.execute("""
                INSERT INTO apex_session_directory VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET title=excluded.title, folder=excluded.folder,
                    tags=excluded.tags, pinned=excluded.pinned
            """, (entry.id, entry.title, entry.folder, json.dumps(entry.tags), entry.pinned))
        return entry

    def search(
        self, text: str = "", *, folder: str | None = None,
        tag: str | None = None, pinned_only: bool = False,
    ) -> list[SessionEntry]:
        terms = _key(text).split()
        folder_key = None if folder is None else _key(_folder(folder))
        tag_key = None if tag is None else _key(tag)
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, title, folder, tags, pinned FROM apex_session_directory "
                "WHERE pinned >= ?", (int(pinned_only),)
            ).fetchall()
        matches = []
        for session_id, title, location, tags_json, pinned in rows:
            tags = tuple(json.loads(tags_json))
            if folder_key is not None and _key(location) != folder_key:
                continue
            if tag_key is not None and tag_key not in tags:
                continue
            haystack = " ".join((_key(title), _key(location), *tags))
            if all(term in haystack for term in terms):
                matches.append(SessionEntry(session_id, title, location, tags, bool(pinned)))
        return sorted(matches, key=lambda row: (not row.pinned, _key(row.title), row.id))


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_102_session_org.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-102-R2 SESSION ORGANIZATION PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
