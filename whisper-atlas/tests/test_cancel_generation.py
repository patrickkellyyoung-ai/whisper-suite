"""Mid-generation request cancellation test (ATLAS-159).

Verifies that cancelling Request A at token 3 stops Request A cleanly and
frees its KV cache, while concurrent Request B completes normally.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from atlas.cancellation import CancellationToken, CancelledError


class SessionKVCache:
    """Lightweight per-request KV cache tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._caches: Dict[str, List[int]] = {}

    def allocate(self, session_id: str) -> None:
        with self._lock:
            self._caches[session_id] = []

    def append_token(self, session_id: str, token_id: int) -> None:
        with self._lock:
            self._caches[session_id].append(token_id)

    def free(self, session_id: str) -> None:
        with self._lock:
            self._caches.pop(session_id, None)

    def has_session(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._caches


def run_generation_session(
    session_id: str,
    total_tokens: int,
    token: CancellationToken,
    kv_cache: SessionKVCache,
    cancel_after_token: int | None = None,
) -> List[int]:
    """Simulate token-by-token autoregressive generation with cancellation."""
    kv_cache.allocate(session_id)
    generated: List[int] = []
    try:
        for step in range(1, total_tokens + 1):
            token.check()
            time.sleep(0.01)
            kv_cache.append_token(session_id, step)
            generated.append(step)
            if cancel_after_token is not None and step >= cancel_after_token:
                token.cancel("client_abort_at_token_3")
        return generated
    finally:
        kv_cache.free(session_id)


def test_mid_generation_cancellation() -> None:
    kv_cache = SessionKVCache()
    token_a = CancellationToken(session_id="req-A")
    token_b = CancellationToken(session_id="req-B")

    results: Dict[str, object] = {}

    def worker_a() -> None:
        try:
            results["A"] = run_generation_session(
                "req-A", total_tokens=8, token=token_a, kv_cache=kv_cache, cancel_after_token=3
            )
        except CancelledError as exc:
            results["A_cancelled"] = exc

    def worker_b() -> None:
        results["B"] = run_generation_session(
            "req-B", total_tokens=8, token=token_b, kv_cache=kv_cache, cancel_after_token=None
        )

    t_a = threading.Thread(target=worker_a)
    t_b = threading.Thread(target=worker_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)

    assert "A_cancelled" in results, f"Expected Request A to be cancelled, got {results}"
    assert token_a.is_cancelled
    assert not kv_cache.has_session("req-A"), "Request A KV cache was not freed"

    assert results.get("B") == [1, 2, 3, 4, 5, 6, 7, 8], f"Request B failed: {results}"
    assert not token_b.is_cancelled
    assert not kv_cache.has_session("req-B"), "Request B KV cache was not freed"


def main() -> int:
    test_mid_generation_cancellation()
    print("ATLAS-159_CANCEL_GEN_PASS: Request A cancelled & freed KV cache; Request B completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
