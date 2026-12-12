"""Session ID and cancellation token primitive for Whisper ATLAS.

CancellationToken is thread-safe and cooperative: long-running work calls
``check()`` (or ``is_cancelled``) at safe points. Tokens are independent, so
cancelling one token never affects its siblings. Each token carries a unique
session ID and may be given an optional timeout (monotonic clock), after which
it reports itself as cancelled with reason ``"timeout"``.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Callable, List, Optional


class CancelledError(RuntimeError):
    """Raised by ``CancellationToken.check()`` once the token is cancelled."""

    def __init__(self, session_id: str, reason: str):
        super().__init__(f"session {session_id} cancelled: {reason}")
        self.session_id = session_id
        self.reason = reason


def new_session_id() -> str:
    """Return a new globally unique session ID (UUID4 hex string)."""
    return uuid.uuid4().hex


class CancellationToken:
    """Thread-safe cooperative cancellation token with callbacks and timeout.

    - ``cancel(reason)`` is idempotent; only the first call sets the reason and
      fires callbacks. Callbacks run exactly once, outside the internal lock.
    - ``on_cancel(cb)`` registers a callback taking the token. If the token is
      already cancelled, the callback runs immediately in the caller's thread.
    - ``timeout`` (seconds, optional) makes the token cancel itself once the
      deadline passes; the check is evaluated lazily on every access and also
      by ``wait()``.
    """

    def __init__(self, timeout: Optional[float] = None, session_id: Optional[str] = None):
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        self.session_id: str = session_id or new_session_id()
        self._lock = threading.RLock()
        self._event = threading.Event()
        self._reason: Optional[str] = None
        self._callbacks: List[Callable[["CancellationToken"], None]] = []
        self._deadline: Optional[float] = (
            None if timeout is None else time.monotonic() + timeout
        )

    # ----- state -------------------------------------------------------
    def _expire_if_due(self) -> None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            self.cancel("timeout")

    @property
    def is_cancelled(self) -> bool:
        self._expire_if_due()
        return self._event.is_set()

    @property
    def reason(self) -> Optional[str]:
        self._expire_if_due()
        return self._reason

    def cancel(self, reason: str = "cancelled") -> bool:
        """Cancel the token. Returns True only for the call that performed the cancel."""
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for cb in callbacks:
            cb(self)
        return True

    # ----- cooperative API ---------------------------------------------
    def check(self) -> None:
        """Raise CancelledError if the token has been cancelled or timed out."""
        if self.is_cancelled:
            raise CancelledError(self.session_id, self._reason or "cancelled")

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until cancelled or ``timeout`` seconds elapse. Returns is_cancelled."""
        if self._deadline is None:
            self._event.wait(timeout)
        else:
            remaining = max(0.0, self._deadline - time.monotonic())
            wait_for = remaining if timeout is None else min(timeout, remaining)
            self._event.wait(wait_for)
        return self.is_cancelled

    def on_cancel(self, callback: Callable[["CancellationToken"], None]) -> None:
        """Register a callback fired once on cancellation (immediately if already cancelled)."""
        with self._lock:
            if not self._event.is_set():
                self._callbacks.append(callback)
                return
        callback(self)

    def __repr__(self) -> str:
        state = f"cancelled:{self._reason}" if self.is_cancelled else "active"
        return f"CancellationToken(session_id={self.session_id!r}, {state})"
