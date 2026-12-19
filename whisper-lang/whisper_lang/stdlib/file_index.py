"""WHISP-454: std.index - local file-tree search indexer.

Walks a directory tree into an inverted index (term -> files) with
per-file token counts, supporting AND search with filename-match
boosting and line snippets, extension/name queries, recency sorts,
incremental refresh diffs, and JSON persistence via the shared
stdlib ``Result`` type:

>>> idx = FileIndex("/my/project").build()
... idx.search("parser tokens")
[SearchHit(path='src/lexer.py', score=..., snippet='...')]
>>> report = idx.refresh()   # re-scan; added/removed/changed counts

Binary files (NUL byte in the first block) are indexed by name/size
only; files over ``max_bytes`` are skipped and counted.  VCS/cache
directories (.git, node_modules, __pycache__, .venv, target) are
excluded by default.
"""
from __future__ import annotations

import fnmatch
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from whisper_lang.stdlib.fs import Err, FsError, Ok

__all__ = ["FileIndex", "FileEntry", "SearchHit", "RefreshReport", "FileIndexError"]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_DEFAULT_EXCLUDE = frozenset({".git", "node_modules", "__pycache__",
                              ".venv", "venv", "target", ".idea"})


class FileIndexError(RuntimeError):
    pass


def _tokenize(text: str) -> list:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class FileEntry:
    path: str                 # relative posix path
    name: str
    ext: str
    size: int
    mtime: float
    line_count: int
    binary: bool = False
    token_counts: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"path": self.path, "name": self.name, "ext": self.ext,
                "size": self.size, "mtime": self.mtime,
                "line_count": self.line_count, "binary": self.binary,
                "token_counts": dict(self.token_counts)}

    @classmethod
    def from_dict(cls, d: dict) -> "FileEntry":
        return cls(path=str(d["path"]), name=str(d["name"]), ext=str(d.get("ext", "")),
                   size=int(d.get("size", 0)), mtime=float(d.get("mtime", 0.0)),
                   line_count=int(d.get("line_count", 0)),
                   binary=bool(d.get("binary", False)),
                   token_counts={str(k): int(v) for k, v in (d.get("token_counts") or {}).items()})


@dataclass(frozen=True)
class SearchHit:
    path: str
    score: float
    snippet: str = ""
    name_match: bool = False


@dataclass(frozen=True)
class RefreshReport:
    added: int
    removed: int
    changed: int
    unchanged: int

    @property
    def total_changes(self) -> int:
        return self.added + self.removed + self.changed


class FileIndex:
    """Inverted-index search over a directory tree."""

    def __init__(self, root: Union[str, Path], max_bytes: int = 1_000_000,
                 exclude_dirs=_DEFAULT_EXCLUDE):
        self._root = Path(root)
        if not self._root.is_dir():
            raise FileIndexError(f"index root is not a directory: {self._root}")
        if max_bytes < 1:
            raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
        self._max_bytes = max_bytes
        self._exclude = frozenset(exclude_dirs)
        self._entries: dict = {}
        self._inverted: dict = {}
        self.skipped_large = 0
        self.skipped_dirs = 0
        self._built_at: Optional[float] = None

    # -- scanning --
    def _scan_entry(self, path: Path) -> Optional[FileEntry]:
        rel = path.relative_to(self._root).as_posix()
        try:
            stat = path.stat()
        except OSError:
            return None
        if stat.st_size > self._max_bytes:
            self.skipped_large += 1
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        binary = b"\x00" in raw[:4096]
        if binary:
            return FileEntry(rel, path.name, path.suffix.lower(), stat.st_size,
                             stat.st_mtime, 0, True, {})
        text = raw.decode("utf-8", errors="replace")
        counts = Counter(_tokenize(path.name + " " + text))
        return FileEntry(rel, path.name, path.suffix.lower(), stat.st_size,
                         stat.st_mtime, text.count("\n") + (0 if text.endswith("\n") or not text else 1),
                         False, dict(counts))

    def _walk(self) -> list:
        found = []
        stack = [self._root]
        while stack:
            current = stack.pop()
            try:
                children = sorted(current.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for child in children:
                if child.is_dir():
                    if child.name in self._exclude or child.name.startswith(".") and child.name != ".":
                        if child.name in self._exclude:
                            self.skipped_dirs += 1
                        continue
                    stack.append(child)
                elif child.is_file():
                    found.append(child)
        return found

    def _rebuild_inverted(self):
        inverted: dict = {}
        for entry in self._entries.values():
            if entry.binary:
                for tok in _tokenize(entry.name):
                    inverted.setdefault(tok, set()).add(entry.path)
                continue
            for tok in entry.token_counts:
                inverted.setdefault(tok, set()).add(entry.path)
        self._inverted = inverted

    def build(self) -> "FileIndex":
        self.skipped_large = 0
        self.skipped_dirs = 0
        entries = {}
        for path in self._walk():
            entry = self._scan_entry(path)
            if entry is not None:
                entries[entry.path] = entry
        self._entries = entries
        self._rebuild_inverted()
        self._built_at = time.time()
        return self

    def refresh(self) -> RefreshReport:
        """Re-scan and diff against the current index by (size, mtime)."""
        old = self._entries
        self.build()
        added = removed = changed = unchanged = 0
        for path, entry in self._entries.items():
            previous = old.get(path)
            if previous is None:
                added += 1
            elif previous.size != entry.size or previous.mtime != entry.mtime:
                changed += 1
            else:
                unchanged += 1
        removed = sum(1 for p in old if p not in self._entries)
        return RefreshReport(added, removed, changed, unchanged)

    # -- accessors --
    def __len__(self) -> int:
        return len(self._entries)

    def paths(self) -> list:
        return sorted(self._entries)

    def entry(self, path: str) -> Optional[FileEntry]:
        return self._entries.get(path)

    def stats(self) -> dict:
        exts: Counter = Counter(e.ext or "(none)" for e in self._entries.values())
        terms = set(self._inverted)
        return {
            "files": len(self._entries),
            "binary_files": sum(1 for e in self._entries.values() if e.binary),
            "total_bytes": sum(e.size for e in self._entries.values()),
            "distinct_terms": len(terms),
            "skipped_large": self.skipped_large,
            "skipped_dirs": self.skipped_dirs,
            "built_at": self._built_at,
            "extensions": dict(sorted(exts.items())),
        }

    def by_extension(self, ext: str) -> list:
        clean = ext.lower().lstrip(".")
        return sorted(e.path for e in self._entries.values() if e.ext.lstrip(".") == clean)

    def by_name(self, pattern: str) -> list:
        """fnmatch over file names (``*.py``, ``test_*.py``...)."""
        return sorted(e.path for e in self._entries.values()
                      if fnmatch.fnmatch(e.name, pattern))

    def recent(self, n: int = 10) -> list:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        ordered = sorted(self._entries.values(), key=lambda e: (-e.mtime, e.path))
        return [e.path for e in ordered[:n]]

    # -- search --
    def _snippet(self, rel_path: str, terms: list) -> str:
        try:
            text = (self._root / rel_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.I)
        for line in text.splitlines():
            if pattern.search(line):
                snippet = line.strip()
                return snippet[:160]
        return ""

    def search(self, query: str, limit: int = 10) -> list:
        """AND search: every query term must occur; filename hits boost."""
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        terms = _tokenize(query)
        if not terms:
            return []
        candidates = None
        for term in terms:
            hits = self._inverted.get(term, set())
            candidates = set(hits) if candidates is None else candidates & hits
            if not candidates:
                return []
        results = []
        for rel in candidates:
            entry = self._entries[rel]
            score = sum(entry.token_counts.get(t, 0) for t in terms)
            name_tokens = set(_tokenize(entry.name))
            name_match = any(t in name_tokens for t in terms)
            if name_match:
                score += 5 * sum(1 for t in terms if t in name_tokens)
            results.append(SearchHit(rel, float(score),
                                     self._snippet(rel, terms), name_match))
        results.sort(key=lambda h: (-h.score, h.path))
        return results[:limit]

    # -- persistence (stdlib Result) --
    def save(self, path: Union[str, Path]):
        payload = {
            "format": "whisp-file-index-v1",
            "root": str(self._root),
            "built_at": self._built_at,
            "skipped_large": self.skipped_large,
            "skipped_dirs": self.skipped_dirs,
            "entries": [self._entries[k].to_dict() for k in sorted(self._entries)],
        }
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            return Err(FsError("EIO", f"cannot save file index: {exc}"))
        return Ok(str(path))

    @classmethod
    def load(cls, path: Union[str, Path], root: Optional[Union[str, Path]] = None):
        p = Path(path)
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Err(FsError("ENOENT", f"file index not found: {p}"))
        except (OSError, json.JSONDecodeError) as exc:
            return Err(FsError("EIO", f"cannot read file index: {exc}"))
        if not isinstance(payload, dict) or payload.get("format") != "whisp-file-index-v1":
            return Err(FsError("EFORMAT", "not a whisp-file-index-v1 file"))
        index_root = Path(root) if root is not None else Path(payload.get("root") or ".")
        try:
            index = cls(index_root)
            for d in payload.get("entries", []):
                entry = FileEntry.from_dict(d)
                index._entries[entry.path] = entry
        except (FileIndexError, KeyError, TypeError, ValueError) as exc:
            return Err(FsError("EFORMAT", f"corrupt file index entry: {exc}"))
        index.skipped_large = int(payload.get("skipped_large", 0))
        index.skipped_dirs = int(payload.get("skipped_dirs", 0))
        index._built_at = payload.get("built_at")
        index._rebuild_inverted()
        return Ok(index)
