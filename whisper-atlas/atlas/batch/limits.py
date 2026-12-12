"""Batch token-budget and VRAM limit guard for Whisper ATLAS.

Dynamically caps concurrent batch size based on free KV-cache VRAM and
token-budget constraints, queuing excess requests cleanly instead of OOMing.
"""
from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.memory.topology import probe_topology


@dataclass
class BatchRequest:
    """Represents a single inference request competing for batch & KV VRAM."""

    request_id: str
    prompt_tokens: int
    max_new_tokens: int = 128

    @property
    def total_tokens_budget(self) -> int:
        return max(1, self.prompt_tokens + self.max_new_tokens)


@dataclass
class GuardSnapshot:
    """Point-in-time admission and queue state."""

    active_count: int
    queued_count: int
    active_tokens: int
    max_batch_tokens: int
    usable_kv_vram_bytes: int
    used_kv_vram_bytes: int


class BatchLimitGuard:
    """Caps concurrent batch size dynamically based on free KV VRAM & token budget."""

    def __init__(
        self,
        kv_bytes_per_token: int = 512 * 1024,
        max_batch_tokens: int = 8192,
        max_batch_size: int = 32,
        usable_kv_vram_bytes: Optional[int] = None,
    ) -> None:
        self.kv_bytes_per_token = max(1, int(kv_bytes_per_token))
        self.max_batch_tokens = max(1, int(max_batch_tokens))
        self.max_batch_size = max(1, int(max_batch_size))
        self._override_vram_bytes = usable_kv_vram_bytes
        self._active: Dict[str, BatchRequest] = {}
        self._queue: Deque[BatchRequest] = deque()

    def current_usable_kv_vram_bytes(self) -> int:
        if self._override_vram_bytes is not None:
            return max(0, int(self._override_vram_bytes))
        topo = probe_topology()
        return topo.total_usable_vram_bytes

    def _active_tokens(self) -> int:
        return sum(r.total_tokens_budget for r in self._active.values())

    def _used_kv_vram_bytes(self) -> int:
        return self._active_tokens() * self.kv_bytes_per_token

    def can_admit(self, req: BatchRequest) -> bool:
        if len(self._active) >= self.max_batch_size:
            return False
        new_tokens = self._active_tokens() + req.total_tokens_budget
        if new_tokens > self.max_batch_tokens:
            return False
        needed_vram = new_tokens * self.kv_bytes_per_token
        if needed_vram > self.current_usable_kv_vram_bytes():
            return False
        return True

    def submit(self, req: BatchRequest) -> bool:
        """Admit request if within budget, otherwise queue it cleanly.

        Returns True if admitted immediately, False if queued.
        """
        if req.request_id in self._active:
            return True
        if not self._queue and self.can_admit(req):
            self._active[req.request_id] = req
            return True
        self._queue.append(req)
        return False

    def drain_queue(self) -> List[BatchRequest]:
        """Admit as many queued requests as current KV VRAM and token budget allow."""
        admitted: List[BatchRequest] = []
        while self._queue and self.can_admit(self._queue[0]):
            req = self._queue.popleft()
            self._active[req.request_id] = req
            admitted.append(req)
        return admitted

    def release(self, request_id: str) -> List[BatchRequest]:
        """Release a completed request and admit any newly-fitting queued requests."""
        self._active.pop(request_id, None)
        return self.drain_queue()

    def snapshot(self) -> GuardSnapshot:
        return GuardSnapshot(
            active_count=len(self._active),
            queued_count=len(self._queue),
            active_tokens=self._active_tokens(),
            max_batch_tokens=self.max_batch_tokens,
            usable_kv_vram_bytes=self.current_usable_kv_vram_bytes(),
            used_kv_vram_bytes=self._used_kv_vram_bytes(),
        )


def main() -> int:
    # 1. Verify live topology integration
    live_guard = BatchLimitGuard()
    live_vram = live_guard.current_usable_kv_vram_bytes()
    assert live_vram > 0, "Expected positive usable VRAM from live GPUs"

    # 2. Verify excess requests queue cleanly instead of OOMing
    # 1024 tokens * 1024 bytes/token = 1 MiB KV VRAM cap -> fits 2 requests of 512 tokens each
    guard = BatchLimitGuard(
        kv_bytes_per_token=1024,
        max_batch_tokens=4096,
        max_batch_size=16,
        usable_kv_vram_bytes=1024 * 1024,
    )
    admitted_flags = [
        guard.submit(BatchRequest(f"req-{i}", prompt_tokens=384, max_new_tokens=128))
        for i in range(5)
    ]
    assert admitted_flags == [True, True, False, False, False], f"Unexpected: {admitted_flags}"
    snap = guard.snapshot()
    assert snap.active_count == 2 and snap.queued_count == 3
    assert snap.used_kv_vram_bytes <= snap.usable_kv_vram_bytes

    # Release one active request -> exactly one queued request should be admitted
    newly_admitted = guard.release("req-0")
    assert [r.request_id for r in newly_admitted] == ["req-2"]
    snap2 = guard.snapshot()
    assert snap2.active_count == 2 and snap2.queued_count == 2
    print(f"Live usable KV VRAM: {live_vram // (1024**2)} MiB")
    print("ATLAS-231 BATCH LIMITS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
