"""`whisper watch <file.wh>` hot-reload runner.

Polls a source file and reruns the supplied runner only when the bytes change.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Callable


class WatchError(ValueError):
    pass


def _check(path: Path) -> Path:
    if path.suffix != ".wh":
        raise WatchError(f"{path} is not a .wh file")
    if not path.is_file():
        raise WatchError(f"{path} does not exist")
    return path


def fingerprint(path: Path) -> str:
    data = _check(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def run_once(path: Path, runner: Callable[[str], int]) -> int:
    text = _check(path).read_text(encoding="utf-8")
    code = runner(text)
    if not isinstance(code, int):
        raise WatchError("runner must return an int exit code")
    return code


def watch(path: Path, runner: Callable[[str], int], *, cycles: int = 1, pause_s: float = 0.0) -> list[tuple[str, int]]:
    """Poll up to `cycles` times. Each content change is one reload event."""
    if cycles < 1:
        raise WatchError("cycles must be positive")
    path = _check(path)
    events: list[tuple[str, int]] = []
    seen = None
    for index in range(cycles):
        if index and pause_s:
            time.sleep(pause_s)
        if not path.is_file():
            events.append(("missing", 1))
            seen = None
            continue
        digest = fingerprint(path)
        if digest == seen:
            events.append(("idle", 0))
            continue
        seen = digest
        events.append(("reload", run_once(path, runner)))
    return events
