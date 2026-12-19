"""WHISP-428: std.vec persistent disk store - WAL journal + snapshots.

:class:`PersistentVectorIndex` extends the WHISP-427
:class:`~whisper_lang.stdlib.vec_lib.VectorIndex` with durable,
incremental persistence in a directory:

>>> idx = PersistentVectorIndex("/path/to/index-dir")
... idx.add("doc1", [1.0, 0.0], {"kind": "note"})   # appended to the WAL now
... idx.remove("doc2")                              # delete is journaled too
... idx.search([1.0, 0.1])                          # plain VectorIndex search

Layout inside the directory:

* ``snapshot.json`` - full index in the whisp-vec-v1 format, written
  atomically (temp file + ``os.replace``) by :meth:`compact`.
* ``journal.log`` - append-only JSON-lines write-ahead log; every
  upsert/delete appends one sequenced record and flushes, so a crash
  loses at most the record being written (a torn final line is
  detected and skipped on open, then truncated).

Opening replays snapshot + journal.  When the journal grows past
``journal_limit`` lines it auto-compacts into a fresh snapshot.
Corrupt snapshot files raise :class:`PersistError`; corrupt journal
lines are skipped and counted in :attr:`skipped_journal_lines`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from whisper_lang.stdlib.vec_lib import VectorIndex

__all__ = ["PersistentVectorIndex", "PersistError"]

SNAPSHOT_NAME = "snapshot.json"
JOURNAL_NAME = "journal.log"


class PersistError(RuntimeError):
    pass


class PersistentVectorIndex(VectorIndex):
    """VectorIndex whose mutations are journaled to disk immediately."""

    def __init__(self, directory, dim: Optional[int] = None,
                 journal_limit: int = 1000):
        super().__init__(dim=dim)
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._journal_limit = journal_limit
        self._seq = 0
        self._journal_lines = 0
        self.skipped_journal_lines = 0
        self._closed = False
        self._load()
        self._journal = open(self._dir / JOURNAL_NAME, "a", encoding="utf-8")

    # -- paths --
    @property
    def directory(self) -> Path:
        return self._dir

    @property
    def snapshot_path(self) -> Path:
        return self._dir / SNAPSHOT_NAME

    @property
    def journal_path(self) -> Path:
        return self._dir / JOURNAL_NAME

    # -- loading / replay --
    def _load(self) -> None:
        if self.snapshot_path.is_file():
            from whisper_lang.stdlib.vec_lib import Ok  # local to avoid cycle feel
            result = VectorIndex.load(self.snapshot_path)
            if not result.is_ok():
                raise PersistError(
                    f"corrupt snapshot {self.snapshot_path}: {result.error}")
            snap = result.value
            self._dim = snap.dim
            self._items = dict(snap._items)
        journal = self._dir / JOURNAL_NAME
        if journal.is_file():
            lines = journal.read_text(encoding="utf-8").splitlines()
            good_lines = []
            for line in lines:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    self._replay_record(record)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    self.skipped_journal_lines += 1
                    continue
                good_lines.append(line)
            # truncate any torn/corrupt tail so appends stay well-formed
            if len(good_lines) != len(lines):
                journal.write_text(
                    "".join(l + "\n" for l in good_lines), encoding="utf-8")
            self._journal_lines = len(good_lines)

    def _replay_record(self, record: dict) -> None:
        op = record["op"]
        seq = int(record.get("seq", 0))
        self._seq = max(self._seq, seq)
        if op == "upsert":
            super().add(record["id"], record["vector"], record.get("metadata") or {})
        elif op == "delete":
            super().remove(record["id"])
        elif op == "clear":
            self._items.clear()
        elif op == "batch":
            for item in record["items"]:
                if len(item) == 2:
                    super().add(item[0], item[1])
                else:
                    super().add(item[0], item[1], item[2] or {})
        else:
            raise ValueError(f"unknown journal op {op!r}")

    # -- journaling --
    def _append(self, record: dict) -> None:
        if self._closed:
            raise PersistError("index is closed")
        self._seq += 1
        record = {"seq": self._seq, **record}
        self._journal.write(json.dumps(record) + "\n")
        self._journal.flush()
        try:
            os.fsync(self._journal.fileno())
        except OSError:
            pass
        self._journal_lines += 1
        if self._journal_lines > self._journal_limit:
            self.compact()

    # -- mutating API (journaled) --
    def add(self, item_id: str, vector, metadata=None) -> None:
        super().add(item_id, vector, metadata)
        vec, meta = super().get(item_id)
        self._append({"op": "upsert", "id": item_id,
                      "vector": list(vec), "metadata": meta})

    def add_many(self, items) -> int:
        items = list(items)
        # base-class add per item (NOT self.add, which would journal each
        # item separately; the batch is one journal record below)
        for item in items:
            if len(item) == 2:
                VectorIndex.add(self, item[0], item[1])
            elif len(item) == 3:
                VectorIndex.add(self, item[0], item[1], item[2])
            else:
                raise ValueError(f"item must be (id, vector[, metadata]), got {item!r}")
        normalized = []
        for item in items:
            vec, meta = super().get(item[0])
            normalized.append([item[0], list(vec), meta])
        self._append({"op": "batch", "items": normalized})
        return len(items)

    def remove(self, item_id: str) -> bool:
        if not super().remove(item_id):
            return False
        self._append({"op": "delete", "id": item_id})
        return True

    def clear(self) -> None:
        for item_id in self.ids():
            super().remove(item_id)
        self._append({"op": "clear"})

    # -- compaction / lifecycle --
    def compact(self) -> None:
        """Snapshot current state atomically, then truncate the journal."""
        plain = VectorIndex(dim=self.dim)
        plain._items = dict(self._items)
        tmp = self._dir / (SNAPSHOT_NAME + ".tmp")
        result = plain.save(tmp)
        if not result.is_ok():
            raise PersistError(f"snapshot failed: {result.error}")
        os.replace(tmp, self.snapshot_path)
        self._journal.flush()
        self._journal.close()
        self.journal_path.write_text("", encoding="utf-8")
        self._journal = open(self.journal_path, "a", encoding="utf-8")
        self._journal_lines = 0

    def flush(self) -> None:
        if not self._closed:
            self._journal.flush()

    def close(self) -> None:
        if not self._closed:
            self._journal.flush()
            self._journal.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


