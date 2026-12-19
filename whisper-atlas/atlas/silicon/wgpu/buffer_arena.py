"""Budgeted reusable GPU storage, an upload staging ring and bounded readbacks."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import prod
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np
import wgpu

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.wgpu_driver import WgpuComputeDriver


@dataclass(frozen=True)
class BufferLease:
    token: int
    buffer: Any
    nbytes: int
    capacity: int


class BufferArena:
    """Caller-owned leases; release rejects pending reads and foreign/stale handles."""

    def __init__(
        self, driver: WgpuComputeDriver, *, budget_bytes: int = 64 * 1024 * 1024,
        staging_slots: int = 2, staging_bytes: int = 64 * 1024,
        readback_workers: int = 2, max_pending: int = 4,
    ) -> None:
        for value in (budget_bytes, staging_slots, staging_bytes, readback_workers, max_pending):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("arena sizes and worker counts must be positive integers")
        staging_bytes = (staging_bytes + 3) // 4 * 4
        if staging_slots * staging_bytes > budget_bytes:
            raise MemoryError("staging ring exceeds the arena budget")
        self.driver = driver
        self.budget_bytes = budget_bytes
        self._staging_size = staging_bytes
        self._staging = []
        try:
            for _ in range(staging_slots):
                self._staging.append(driver.device.create_buffer(
                    size=staging_bytes, usage=wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST,
                ))
        except wgpu.GPUError:
            for buffer in self._staging:
                buffer.destroy()
            raise
        self._allocated = staging_slots * staging_bytes
        self._buffers: list[Any] = []
        self._free: list[tuple[Any, int]] = []
        self._leases: dict[int, BufferLease] = {}
        self._pins: dict[int, int] = {}
        self._next_token = 0
        self._next_stage = 0
        self._closing = False
        self._closed = False
        self._lock = threading.RLock()
        self._close_lock = threading.Lock()
        self._capacity = threading.BoundedSemaphore(max_pending)
        self._pool = ThreadPoolExecutor(max_workers=readback_workers, thread_name_prefix="silicon-readback")

    def _open(self) -> None:
        if self._closing or self._closed:
            raise RuntimeError("buffer arena is closing or closed")

    def _lease(self, lease: BufferLease) -> None:
        if self._closed or self._leases.get(lease.token) is not lease:
            raise ValueError("foreign, released or closed buffer lease")

    @property
    def allocated_bytes(self) -> int:
        with self._lock:
            return self._allocated

    def allocate(self, nbytes: int) -> BufferLease:
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 1:
            raise ValueError("buffer size must be a positive integer")
        capacity = (nbytes + 3) // 4 * 4
        with self._lock:
            self._open()
            matches = [(i, entry) for i, entry in enumerate(self._free) if entry[1] >= capacity]
            if matches:
                i, (buffer, capacity) = min(matches, key=lambda entry: entry[1][1])
                self._free.pop(i)
            else:
                while self._free and self._allocated + capacity > self.budget_bytes:
                    unused, size = self._free.pop()
                    unused.destroy()
                    self._buffers.remove(unused)
                    self._allocated -= size
                if self._allocated + capacity > self.budget_bytes:
                    raise MemoryError("GPU storage allocation exceeds arena budget")
                buffer = self.driver.create_empty_storage_buffer(capacity)
                self._buffers.append(buffer)
                self._allocated += capacity
            self._next_token += 1
            lease = BufferLease(self._next_token, buffer, nbytes, capacity)
            self._leases[lease.token] = lease
            return lease

    def release(self, lease: BufferLease) -> None:
        with self._lock:
            self._lease(lease)
            if self._pins.get(lease.token, 0):
                raise RuntimeError("buffer has pending asynchronous readbacks")
            del self._leases[lease.token]
            self._free.append((lease.buffer, lease.capacity))

    def upload(self, lease: BufferLease, data: np.ndarray) -> None:
        array = np.ascontiguousarray(data)
        if array.dtype.hasobject or array.nbytes != lease.nbytes or array.nbytes % 4:
            raise ValueError("upload must match lease bytes and use four-byte aligned non-object data")
        with self._lock:
            self._open()
            self._lease(lease)
            if self._pins.get(lease.token, 0):
                raise RuntimeError("cannot overwrite a buffer during asynchronous readback")
            raw = memoryview(array).cast("B")
            for offset in range(0, array.nbytes, self._staging_size):
                count = min(self._staging_size, array.nbytes - offset)
                stage = self._staging[self._next_stage]
                self._next_stage = (self._next_stage + 1) % len(self._staging)
                self.driver.device.queue.write_buffer(stage, 0, raw[offset:offset + count])
                encoder = self.driver.device.create_command_encoder()
                encoder.copy_buffer_to_buffer(stage, 0, lease.buffer, offset, count)
                self.driver.device.queue.submit([encoder.finish()])

    def read(self, lease: BufferLease, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
        dtype = np.dtype(dtype)
        if (dtype.hasobject or not shape or any(isinstance(n, bool) or not isinstance(n, int) or n < 1
                                               for n in shape) or prod(shape) * dtype.itemsize != lease.nbytes
                or lease.nbytes % 4):
            raise ValueError("readback dtype and shape must match aligned lease bytes")
        with self._lock:
            self._lease(lease)
            raw = self.driver.device.queue.read_buffer(lease.buffer, size=lease.nbytes)
            return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()

    def read_async(self, lease: BufferLease, dtype: Any, shape: tuple[int, ...]) -> Future[np.ndarray]:
        with self._lock:
            self._open()
            self._lease(lease)
            if not self._capacity.acquire(blocking=False):
                raise RuntimeError("asynchronous readback capacity reached")
            self._pins[lease.token] = self._pins.get(lease.token, 0) + 1

            def unpin() -> None:
                with self._lock:
                    self._pins[lease.token] -= 1
                    if not self._pins[lease.token]:
                        del self._pins[lease.token]
                self._capacity.release()

            def execute() -> np.ndarray:
                try:
                    return self.read(lease, dtype, shape)
                finally:
                    unpin()

            try:
                future = self._pool.submit(execute)
            except RuntimeError:
                unpin()
                raise
            future.add_done_callback(lambda result: unpin() if result.cancelled() else None)
            return future

    def close(self) -> None:
        with self._close_lock:
            self._close()

    def _close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closing = True
        self._pool.shutdown(wait=True)
        self.driver.device.queue.on_submitted_work_done_sync()
        with self._lock:
            for buffer in [*self._buffers, *self._staging]:
                buffer.destroy()
            self._buffers.clear()
            self._staging.clear()
            self._leases.clear()
            self._free.clear()
            self._allocated = 0
            self._closed = True

    def __enter__(self) -> BufferArena:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_153_buffer_arena.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_153_BUFFER_ARENA_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
