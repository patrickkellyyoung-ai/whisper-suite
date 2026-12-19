"""Request cancellation wired into the decode loop (ATLAS3-106).

``CancelToken`` can be cancelled from any thread, explicitly or by a deadline.
``decode_loop`` checks the token before every token it generates, so a request
stops within one decode step of being cancelled. The loop returns the tokens
produced so far with ``finish = "cancelled"``, and the caller keeps the partial
output.

* ``cancel(reason)``: first reason wins; later calls are no-ops.
* ``deadline``: an absolute time on the injected clock; past it the token
  counts as cancelled with reason ``"deadline"``.
* ``decode_loop(step, sample, token, max_tokens, eos_id)``: ``step(ids)``
  returns logits for the next position, ``sample(logits)`` returns a token id.
  Finish reasons: ``eos``, ``length``, ``cancelled``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

FINISH_EOS = "eos"
FINISH_LENGTH = "length"
FINISH_CANCELLED = "cancelled"


class CancelledError(RuntimeError):
    """Raised by ``CancelToken.raise_if_cancelled``."""


class CancelToken:
    def __init__(self, deadline: float | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self._lock = threading.Lock()
        self._reason: str | None = None
        self._deadline = deadline
        self._clock = clock

    def cancel(self, reason: str = "cancelled") -> bool:
        """Cancel the token. Returns True only for the call that set the reason."""
        if not reason:
            raise ValueError("a cancel reason is required")
        with self._lock:
            if self._reason is None:
                self._reason = reason
                return True
            return False

    def is_cancelled(self) -> bool:
        with self._lock:
            if self._reason is not None:
                return True
        if self._deadline is not None and self._clock() >= self._deadline:
            self.cancel("deadline")
            return True
        return False

    @property
    def reason(self) -> str | None:
        if self.is_cancelled():
            with self._lock:
                return self._reason
        return None

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise CancelledError(self.reason or "cancelled")


@dataclass
class DecodeResult:
    ids: list[int] = field(default_factory=list)
    finish: str = FINISH_LENGTH
    reason: str | None = None


def decode_loop(step: Callable[[list[int]], object], sample: Callable[[object], int],
                token: CancelToken | None, max_tokens: int, eos_id: int | None) -> DecodeResult:
    """Generate up to ``max_tokens`` tokens, checking cancellation before each step."""
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    res = DecodeResult()
    for _ in range(max_tokens):
        if token is not None and token.is_cancelled():
            res.finish = FINISH_CANCELLED
            res.reason = token.reason
            return res
        logits = step(res.ids)
        tok = int(sample(logits))
        if eos_id is not None and tok == eos_id:
            res.finish = FINISH_EOS
            return res
        res.ids.append(tok)
    if token is not None and token.is_cancelled():
        res.finish = FINISH_CANCELLED
        res.reason = token.reason
        return res
    res.finish = FINISH_LENGTH
    return res


def greedy(logits) -> int:
    best = 0
    best_v = None
    for i, v in enumerate(logits):
        if best_v is None or v > best_v:
            best, best_v = i, v
    return best


def cancel_after(token: CancelToken, n_steps: int, reason: str = "user") -> Callable:
    """Helper for tests: a step function that cancels after ``n_steps`` calls."""
    count = {"n": 0}

    def step(ids):
        count["n"] += 1
        if count["n"] >= n_steps:
            token.cancel(reason)
        return [0.0, 1.0]

    return step


__all__ = [
    "CancelToken", "CancelledError", "DecodeResult", "decode_loop", "greedy",
    "cancel_after", "FINISH_EOS", "FINISH_LENGTH", "FINISH_CANCELLED",
]
