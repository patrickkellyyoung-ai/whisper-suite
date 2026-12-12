"""Owned session KV blocks with synchronous, bounded pinned-RAM swapping.

Only inactive sessions can be swapped. Callers must not retain GPU block
references beyond activate(): external references necessarily prevent freeing
their allocations. No disk files or model weights are involved.
"""
from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

import torch


@dataclass
class _Session:
    device: torch.device
    blocks: tuple[torch.Tensor, ...]
    last_used: float
    swapped: bool = False
    active: int = 0

    @property
    def nbytes(self) -> int:
        return sum(block.numel() * block.element_size() for block in self.blocks)


class KVSwapper:
    """Own allocations, not external aliases; restore before the next active turn."""

    def __init__(self, max_host_bytes: int, *, clock: Callable[[], float] = time.monotonic):
        if (isinstance(max_host_bytes, bool) or not isinstance(max_host_bytes, int)
                or max_host_bytes < 0):
            raise ValueError("max_host_bytes must be a nonnegative integer")
        self.max_host_bytes = max_host_bytes
        self._clock = clock
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.RLock()

    @property
    def host_bytes(self) -> int:
        with self._lock:
            return sum(session.nbytes for session in self._sessions.values() if session.swapped)

    def create_session(self, session_id: str, shapes: Sequence[tuple[int, ...]],
                       *, device: str | torch.device = "cuda:0",
                       dtype: torch.dtype = torch.float16) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a nonempty string")
        if not shapes or any(
            not shape or any(isinstance(n, bool) or not isinstance(n, int) or n < 1
                             for n in shape) for shape in shapes
        ):
            raise ValueError("KV block shapes must have positive integer dimensions")
        target = torch.device(device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("KV swapper supports CPU and CUDA devices")
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"session already exists: {session_id}")
            blocks = tuple(torch.empty(shape, device=target, dtype=dtype) for shape in shapes)
            self._sessions[session_id] = _Session(target, blocks, self._clock())

    def _session(self, session_id: str) -> _Session:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise KeyError(f"unknown KV session: {session_id}") from None

    @contextmanager
    def activate(self, session_id: str) -> Iterator[tuple[torch.Tensor, ...]]:
        with self._lock:
            self.restore(session_id)
            session = self._session(session_id)
            session.active += 1
            session.last_used = self._clock()
            blocks = session.blocks
        try:
            yield blocks
        finally:
            with self._lock:
                session.active -= 1
                session.last_used = self._clock()

    def swap(self, session_id: str) -> bool:
        with self._lock:
            session = self._session(session_id)
            if session.active:
                raise RuntimeError(f"cannot swap active KV session: {session_id}")
            if session.swapped:
                return False
            if session.device.type != "cuda":
                raise ValueError("only CUDA KV allocations can be swapped to pinned RAM")
            if self.host_bytes + session.nbytes > self.max_host_bytes:
                raise MemoryError("pinned KV host-memory budget exceeded")
            torch.cuda.synchronize(session.device)
            host = tuple(torch.empty_like(block, device="cpu", pin_memory=True)
                         for block in session.blocks)
            for target, source in zip(host, session.blocks):
                target.copy_(source, non_blocking=False)
            session.blocks = host
            session.swapped = True
            # Release this function's final source alias before emptying allocator caches.
            del source
            with torch.cuda.device(session.device):
                torch.cuda.empty_cache()
            return True

    def restore(self, session_id: str) -> bool:
        with self._lock:
            session = self._session(session_id)
            if not session.swapped:
                return False
            # Publish only after every copy succeeds; failures leave pinned blocks intact.
            restored = tuple(block.to(session.device, non_blocking=False)
                             for block in session.blocks)
            session.blocks = restored
            session.swapped = False
            session.last_used = self._clock()
            return True

    def swap_idle(self, ttl_seconds: float, *, now: float | None = None) -> list[str]:
        if not math.isfinite(ttl_seconds) or ttl_seconds < 0:
            raise ValueError("ttl_seconds must be nonnegative and finite")
        stamp = self._clock() if now is None else now
        if not math.isfinite(stamp):
            raise ValueError("now must be finite")
        with self._lock:
            idle = [name for name, session in self._sessions.items()
                    if not session.active and not session.swapped
                    and session.device.type == "cuda"
                    and stamp - session.last_used >= ttl_seconds]
            swapped = []
            for name in sorted(idle, key=lambda name: self._sessions[name].last_used):
                self.swap(name)
                swapped.append(name)
            return swapped

    def status(self, session_id: str) -> dict:
        with self._lock:
            session = self._session(session_id)
            return {
                "device": str(session.device), "swapped": session.swapped,
                "active": session.active, "nbytes": session.nbytes,
                "gpu_bytes": session.nbytes if not session.swapped and
                             session.device.type == "cuda" else 0,
                "host_bytes": session.nbytes if session.swapped else 0,
                "pinned": session.swapped and all(block.is_pinned() for block in session.blocks),
            }

    def close_session(self, session_id: str) -> None:
        with self._lock:
            session = self._session(session_id)
            if session.active:
                raise RuntimeError(f"cannot close active KV session: {session_id}")
            del self._sessions[session_id]


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("ATLAS-411 smoke requires a real CUDA device")
    manager = KVSwapper(4 * 1024 ** 2)
    manager.create_session("chat", [(1, 4, 256, 64)] * 2)
    with manager.activate("chat") as blocks:
        for block in blocks:
            block.copy_(torch.arange(block.numel(), device=block.device).reshape(block.shape) % 257)
        expected = tuple(block.cpu() for block in blocks)
    del blocks, block
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    manager.swap("chat")
    after = torch.cuda.memory_allocated()
    swapped = manager.status("chat")
    if not swapped["pinned"] or before - after < swapped["nbytes"]:
        raise AssertionError("swap did not release owned GPU allocations into pinned RAM")
    with manager.activate("chat") as blocks:
        for actual, reference in zip(blocks, expected):
            if not torch.equal(actual.cpu().view(torch.uint8), reference.view(torch.uint8)):
                raise AssertionError("restored KV bytes changed")
    del blocks, actual
    if manager.host_bytes:
        raise AssertionError("restored session retained pinned swap allocations")
    manager.close_session("chat")
    print(f"kv_bytes={swapped['nbytes']} gpu_bytes_freed={before - after} pinned=True bit_exact=True")
    print("ATLAS_411_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
