"""Per-request streaming backpressure and disconnect detector for Whisper ATLAS.

Detects dropped SSE/NDJSON client sockets and immediately cancels generation,
freeing the active batch slot within 1 decode step.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Set


@dataclass
class StreamSession:
    """Tracks per-request streaming queue, backpressure, and disconnect state."""

    request_id: str
    max_queue_size: int = 64
    queue: asyncio.Queue[Optional[Dict[str, Any]]] = field(init=False)
    cancelled: bool = False
    disconnect_reason: Optional[str] = None
    tokens_emitted: int = 0
    backpressure_events: int = 0

    def __post_init__(self) -> None:
        self.queue = asyncio.Queue(maxsize=max(1, int(self.max_queue_size)))

    def cancel(self, reason: str = "client_disconnected") -> None:
        if not self.cancelled:
            self.cancelled = True
            self.disconnect_reason = reason
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    async def push_token(self, token_payload: Dict[str, Any], timeout_s: float = 0.05) -> bool:
        """Push a decoded token to the client stream with backpressure awareness.

        Returns False if the session was cancelled or backpressure timed out.
        """
        if self.cancelled:
            return False
        try:
            await asyncio.wait_for(self.queue.put(token_payload), timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            self.backpressure_events += 1
            return False

    def finish(self) -> None:
        if not self.cancelled:
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                pass


class DisconnectDetector:
    """Monitors client disconnect state and frees batch slots within 1 decode step."""

    def __init__(
        self,
        is_disconnected: Callable[[], Awaitable[bool]],
        on_cancel: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._is_disconnected = is_disconnected
        self._on_cancel = on_cancel

    async def check_and_cancel(self, session: StreamSession) -> bool:
        """Return True if client disconnected (and cancel session + free slot)."""
        if session.cancelled:
            return True
        try:
            dropped = await self._is_disconnected()
        except Exception:
            dropped = True
        if dropped:
            session.cancel("socket_dropped")
            if self._on_cancel is not None:
                self._on_cancel(session.request_id)
            return True
        return False


async def stream_tokens(
    session: StreamSession,
    detector: DisconnectDetector,
    fmt: str = "sse",
) -> AsyncIterator[str]:
    """Yield formatted SSE or NDJSON chunks until completion or disconnect."""
    while True:
        if await detector.check_and_cancel(session):
            break
        try:
            item = await asyncio.wait_for(session.queue.get(), timeout=0.05)
        except asyncio.TimeoutError:
            continue
        if item is None:
            break
        session.tokens_emitted += 1
        encoded = json.dumps(item)
        if fmt == "ndjson":
            yield encoded + "\n"
        else:
            yield f"data: {encoded}\n\n"


async def _run_acceptance_test() -> None:
    active_slots: Set[str] = {"req-drop"}
    session = StreamSession(request_id="req-drop", max_queue_size=4)
    client_alive = True

    async def is_disconnected() -> bool:
        return not client_alive

    def free_slot(req_id: str) -> None:
        active_slots.discard(req_id)

    detector = DisconnectDetector(is_disconnected=is_disconnected, on_cancel=free_slot)

    async def producer() -> int:
        steps = 0
        for i in range(20):
            if await detector.check_and_cancel(session):
                return steps
            ok = await session.push_token({"token": f"tok-{i}", "index": i})
            if not ok:
                return steps
            steps += 1
            await asyncio.sleep(0.005)
        session.finish()
        return steps

    prod_task = asyncio.create_task(producer())
    emitted = []
    async for chunk in stream_tokens(session, detector, fmt="sse"):
        emitted.append(chunk)
        if len(emitted) == 2:
            # Simulate dropped client socket after 2 tokens
            client_alive = False

    steps_run = await prod_task
    assert session.cancelled is True, "Session should be marked cancelled"
    assert "req-drop" not in active_slots, "Slot must be freed within 1 decode step"
    assert steps_run <= 3, f"Expected generation to stop within 1 decode step, ran {steps_run}"
    print(f"Emitted {len(emitted)} SSE chunks before disconnect; stopped at step {steps_run}; slots={active_slots}")


def main() -> int:
    asyncio.run(_run_acceptance_test())
    print("ATLAS-233 STREAMING BACKPRESSURE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
