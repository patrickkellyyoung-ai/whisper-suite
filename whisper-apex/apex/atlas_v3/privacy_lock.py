"""Offline-only privacy lock switch: hard-blocks all cloud calls (APEX2-085-R2).

Two layers, so that a missed call site still cannot leave the machine:

1. PrivacyLock.guard(fn) wraps any cloud-bound callable. While the lock is on,
   calling it raises PrivacyLockError before the callable runs.

2. PrivacyLock.network_fence() is a context manager that, while the lock is on,
   replaces socket.socket.connect and socket.create_connection so that any
   connection to a non-loopback address is refused before a packet is sent.
   The originals are restored when the block exits.

Loopback (127.0.0.0/8, ::1, localhost) stays reachable, because the local
ATLAS and Ollama backends run on loopback. The lock fails closed: it refuses
when it cannot decide an address is loopback.
"""

from __future__ import annotations

import ipaddress
import socket
import threading
from contextlib import contextmanager
from functools import wraps
from typing import Callable, Iterator, Optional

ERR_LOCKED = "privacy_locked"
ERR_NON_LOOPBACK = "non_loopback_blocked"


class PrivacyLockError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def is_loopback(host) -> bool:
    """True only for addresses that are provably loopback. Anything unparsed is not loopback."""
    if isinstance(host, bytes):
        try:
            host = host.decode("ascii")
        except UnicodeDecodeError:
            return False
    if not isinstance(host, str):
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


class PrivacyLock:
    def __init__(self, locked: bool = True):
        self._lock = threading.Lock()
        self._locked = bool(locked)
        self._blocked_attempts = []
        self._fence_depth = 0
        self._orig_connect = None
        self._orig_create = None

    @property
    def locked(self) -> bool:
        with self._lock:
            return self._locked

    @property
    def blocked_attempts(self):
        with self._lock:
            return list(self._blocked_attempts)

    def lock(self) -> None:
        with self._lock:
            self._locked = True

    def unlock(self) -> None:
        with self._lock:
            self._locked = False

    def _record(self, what: str) -> None:
        with self._lock:
            self._blocked_attempts.append(what)

    def guard(self, fn: Callable) -> Callable:
        """Wrap a cloud-bound callable so it refuses to run while the lock is on."""
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if self.locked:
                self._record(f"call:{getattr(fn, '__name__', 'callable')}")
                raise PrivacyLockError(ERR_LOCKED, "offline-only mode is on; cloud call refused")
            return fn(*args, **kwargs)

        return wrapper

    @contextmanager
    def network_fence(self) -> Iterator[None]:
        """While the lock is on, refuse every socket connection to a non-loopback host."""
        lock_ref = self

        def fenced_connect(sock, address):
            if lock_ref.locked:
                host = address[0] if isinstance(address, tuple) and address else address
                if not is_loopback(host):
                    lock_ref._record(f"connect:{host}")
                    raise PrivacyLockError(ERR_NON_LOOPBACK, f"blocked connection to {host!r}")
            return lock_ref._orig_connect(sock, address)

        def fenced_create(address, *args, **kwargs):
            if lock_ref.locked:
                host = address[0] if isinstance(address, tuple) and address else address
                if not is_loopback(host):
                    lock_ref._record(f"create_connection:{host}")
                    raise PrivacyLockError(ERR_NON_LOOPBACK, f"blocked connection to {host!r}")
            return lock_ref._orig_create(address, *args, **kwargs)

        with self._lock:
            self._fence_depth += 1
            if self._fence_depth == 1:
                self._orig_connect = socket.socket.connect
                self._orig_create = socket.create_connection
                socket.socket.connect = fenced_connect
                socket.create_connection = fenced_create
        try:
            yield
        finally:
            with self._lock:
                self._fence_depth -= 1
                if self._fence_depth == 0:
                    socket.socket.connect = self._orig_connect
                    socket.create_connection = self._orig_create
                    self._orig_connect = None
                    self._orig_create = None


_default: Optional[PrivacyLock] = None


def default_lock() -> PrivacyLock:
    global _default
    if _default is None:
        _default = PrivacyLock(locked=True)
    return _default


def main() -> int:
    """Run the APEX2-085-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    import sys
    from pathlib import Path

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_085_privacy_lock.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-085-R2 PASS: offline-only privacy lock verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
