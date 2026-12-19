"""Kernel-backed advisory single-instance locks; sidecar files are never deleted."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import argparse
import errno
import math
import os
from pathlib import Path
import threading
import time


class LockUnavailable(TimeoutError):
    pass


def _duration(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


class FileLock:
    """Cooperating scripts must use the same persistent path on a local filesystem."""

    def __init__(self, path: str | Path, *, timeout: float = 0, poll_interval: float = 0.02):
        self.path = Path(path).resolve()
        self.timeout = _duration(timeout, "timeout")
        self.poll_interval = _duration(poll_interval, "poll_interval", positive=True)
        self._handle = None
        self._guard = threading.Lock()

    @staticmethod
    def _lock(handle, unlock=False):
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN if unlock else fcntl.LOCK_EX | fcntl.LOCK_NB)

    def acquire(self):
        with self._guard:
            if self._handle is not None:
                raise RuntimeError("this lock instance is already held")
            handle = self.path.open("a+b")
            acquired = False
            deadline = time.monotonic() + self.timeout
            try:
                while True:
                    try:
                        self._lock(handle)
                        acquired = True
                        self._handle = handle
                        return self
                    except OSError as error:
                        if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise LockUnavailable(f"lock is held: {self.path}") from error
                        time.sleep(min(self.poll_interval, remaining))
            finally:
                if not acquired:
                    handle.close()

    def release(self):
        with self._guard:
            if self._handle is not None:
                handle, self._handle = self._handle, None
                try:
                    self._lock(handle, unlock=True)
                finally:
                    handle.close()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *_):
        self.release()


EXPORTS = {"FileLock": FileLock, "LockUnavailable": LockUnavailable}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--timeout", type=float, default=0)
    args = parser.parse_args()
    with FileLock(args.path, timeout=args.timeout):
        print("lock acquired")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
