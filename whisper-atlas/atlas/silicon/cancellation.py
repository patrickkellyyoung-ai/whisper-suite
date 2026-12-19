"""Per-request cancellation registry for Silicon generation and streaming.

Cancellation is cooperative: generation loops should call ``token.check()``
between decode steps. A running CUDA kernel cannot be safely interrupted by
this API; registered callbacks may stop a producer or release request-owned
resources after the next safe point.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from atlas.cancellation import CancelledError, CancellationToken


@dataclass(frozen=True)
class RequestState:
    request_id: str
    cancelled: bool
    reason: str | None


class RequestCancellationRegistry:
    """Thread-safe lifecycle manager for independent inference request tokens."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._requests: dict[str, CancellationToken] = {}

    def begin(self, request_id: str, *, timeout: float | None = None) -> CancellationToken:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        token = CancellationToken(timeout=timeout, session_id=request_id)
        with self._lock:
            if request_id in self._requests:
                raise ValueError(f"request already active: {request_id}")
            self._requests[request_id] = token
        return token

    def get(self, request_id: str) -> CancellationToken:
        with self._lock:
            try:
                return self._requests[request_id]
            except KeyError:
                raise KeyError(f"unknown request: {request_id}") from None

    def cancel(self, request_id: str, reason: str = "client_abort") -> bool:
        """Signal one active request; return False only if it was already cancelled."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a nonempty string")
        return self.get(request_id).cancel(reason)

    def state(self, request_id: str) -> RequestState:
        token = self.get(request_id)
        return RequestState(request_id, token.is_cancelled, token.reason)

    def finish(self, request_id: str) -> bool:
        """Forget a completed request. Returns False if it was already removed."""
        with self._lock:
            return self._requests.pop(request_id, None) is not None

    def active_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._requests))


def abort_generation(registry: RequestCancellationRegistry, request_id: str,
                     *, reason: str = "client_abort") -> RequestState:
    """Convenience endpoint operation: cancel and return the request state."""
    registry.cancel(request_id, reason)
    return registry.state(request_id)


def generate_with_cancellation(generator, prompt_tokens, config, token: CancellationToken):
    """Yield a generator's tokens while ensuring checks at decode safe points.

    StreamingGenerator already accepts the ATLAS token contract. This adapter
    checks before starting and forwards the token so its loop can stop between
    decode operations.
    """
    if not hasattr(generator, "generate") or not callable(generator.generate):
        raise TypeError("generator must provide generate(prompt_tokens, config, cancel_token)")
    token.check()
    yield from generator.generate(prompt_tokens, config, token)


__all__ = ["CancelledError", "CancellationToken", "RequestState",
           "RequestCancellationRegistry", "abort_generation", "generate_with_cancellation"]


def main() -> int:
    registry = RequestCancellationRegistry()
    token = registry.begin("silicon-smoke")
    registry.cancel("silicon-smoke", "smoke_abort")
    try:
        token.check()
    except CancelledError:
        print("SILICON-105 PASS")
        return 0
    raise RuntimeError("cancellation smoke did not abort")


if __name__ == "__main__":
    raise SystemExit(main())
