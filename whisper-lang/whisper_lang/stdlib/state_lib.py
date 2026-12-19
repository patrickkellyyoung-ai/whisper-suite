"""Atomic JSON state with validated backups and cooperating-writer process locks."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import errno
import _thread
import json
import os
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from whisper_lang.stdlib.fs import Err
from whisper_lang.stdlib.fs_v2 import write_atomic

__all__ = ["StateStore", "StateError", "load", "save", "update", "restore_backup"]
_LOCKS: dict[str, _thread.RLock] = {}
_LOCKS_LOCK = threading.Lock()


class StateError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _invalid_constant(value: str):
    raise StateError("CORRUPT_STATE", f"nonfinite JSON constant {value}")


class StateStore:
    """Bounded JSON-object state, atomic primary writes and one previous-good backup.

    load never silently replaces corrupt state with defaults or a backup.
    restore_backup is explicit. Participating processes lock a persistent sidecar;
    direct external writers are outside this advisory ownership contract.
    The filesystem helper supplies temp-file/fsync/atomic-replace writes.
    """

    def __init__(self, path: Path | str, *, max_bytes: int = 8 * 1024 * 1024):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise StateError("INVALID_INPUT", "max_bytes must be a positive integer")
        self.path = Path(path).resolve()
        self.backup_path = self.path.with_name(self.path.name + ".bak")
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.max_bytes = max_bytes
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCKS_LOCK:
            self._thread_lock = _LOCKS.setdefault(str(self.path), threading.RLock())

    @contextmanager
    def _locked(self):
        with self._thread_lock:
            with self.lock_path.open("a+b") as handle:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    def acquire():
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

                    def release():
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    def acquire():
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

                    def release():
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                deadline = time.monotonic() + 10
                while True:
                    try:
                        acquire()
                        break
                    except OSError as error:
                        if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        if time.monotonic() >= deadline:
                            raise StateError("STATE_BUSY", "state lock acquisition timed out") from error
                        time.sleep(0.01)
                try:
                    handle.seek(0)
                    if not handle.read(1):
                        handle.write(b"0")
                        handle.flush()
                    yield
                finally:
                    release()

    def _read(self, path: Path) -> tuple[bytes, dict]:
        with path.open("rb") as handle:
            raw = handle.read(self.max_bytes + 1)
        if len(raw) > self.max_bytes:
            raise StateError("STATE_TOO_LARGE", "state file exceeds max_bytes")
        try:
            state = json.loads(raw.decode("utf-8"), parse_constant=_invalid_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise StateError("CORRUPT_STATE", f"invalid UTF-8 JSON state in {path}") from error
        if not isinstance(state, dict):
            raise StateError("CORRUPT_STATE", "state must be a JSON object")
        return raw, state

    def _encode(self, state: dict) -> bytes:
        if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
            raise StateError("INVALID_STATE", "state must be a dict with string keys")
        try:
            raw = (json.dumps(state, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        except (TypeError, ValueError) as error:
            raise StateError("INVALID_STATE", "state values must be finite JSON data") from error
        if len(raw) > self.max_bytes:
            raise StateError("STATE_TOO_LARGE", "encoded state exceeds max_bytes")
        return raw

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        result = write_atomic(path, data)
        if isinstance(result, Err):
            raise StateError(result.error.code, result.error.message)

    def _current(self) -> dict:
        return self._read(self.path)[1] if self.path.exists() else {}

    def _save(self, state: dict) -> dict:
        raw = self._encode(state)
        if self.path.exists():
            previous, _ = self._read(self.path)
            self._write(self.backup_path, previous)
        self._write(self.path, raw)
        return json.loads(raw)

    def load(self) -> dict:
        with self._locked():
            return self._current()

    def save(self, state: dict) -> dict:
        with self._locked():
            return self._save(state)

    def update(self, changes: dict | Callable[[dict], dict]) -> dict:
        with self._locked():
            current = self._current()
            if callable(changes):
                candidate = changes(current)
            elif isinstance(changes, dict):
                candidate = {**current, **changes}
            else:
                raise StateError("INVALID_INPUT", "update requires a dict or state-transform callable")
            return self._save(candidate)

    def restore_backup(self) -> dict:
        with self._locked():
            raw, state = self._read(self.backup_path)
            self._write(self.path, raw)
            return state


def load(path: Path | str) -> dict:
    return StateStore(path).load()


def save(path: Path | str, state: dict) -> dict:
    return StateStore(path).save(state)


def update(path: Path | str, changes: dict | Callable[[dict], dict]) -> dict:
    return StateStore(path).update(changes)


def restore_backup(path: Path | str) -> dict:
    return StateStore(path).restore_backup()


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v02" / "test_whisp_336_state.py"), "-q"])
    if result == 0:
        print("WHISP_336_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
