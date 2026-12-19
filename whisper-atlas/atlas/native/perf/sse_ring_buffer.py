"""Fixed, page-locked staging for native server-sent events."""
from __future__ import annotations

import ctypes
import mmap
import os
import sys
from pathlib import Path
from threading import Lock
from typing import BinaryIO


def _lock_pages(storage: mmap.mmap) -> None:
    address = ctypes.addressof(ctypes.c_char.from_buffer(storage))
    if os.name == "nt":
        lock = ctypes.WinDLL("kernel32", use_last_error=True).VirtualLock
        lock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lock.restype = ctypes.c_int
        if not lock(address, len(storage)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        lock = ctypes.CDLL(None, use_errno=True).mlock
        lock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lock.restype = ctypes.c_int
        if lock(address, len(storage)):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))


class SSERingBuffer:
    """Bounded FIFO with no payload-buffer growth or socket wait on enqueue.

    False from try_write means the complete input was refused; the caller
    owns retry/backpressure. A single consumer drains staged bytes into a
    binary stream. Socket I/O can still block; it does not hold the state lock.
    """

    def __init__(self, capacity: int = 16 * 1024, *, pin: bool = True):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError("capacity must be a positive byte count")
        self.capacity = capacity
        self._data = mmap.mmap(-1, capacity)
        try:
            if pin:
                _lock_pages(self._data)
        except (OSError, AttributeError):
            self._data.close()
            raise
        self._read = self._write = self._size = 0
        self._state = Lock()
        self._consumer = Lock()

    def __enter__(self) -> SSERingBuffer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._consumer, self._state:
            # Unmapping releases the page lock on Windows and POSIX.
            self._data.close()

    def try_write(self, frame: bytes | memoryview) -> bool:
        length = len(frame)
        if length > self.capacity:
            raise ValueError("frame exceeds ring capacity")
        with self._state:
            if self._data.closed:
                raise ValueError("ring is closed")
            if length > self.capacity - self._size:
                return False
            first = min(length, self.capacity - self._write)
            with memoryview(frame) as source:
                self._data[self._write:self._write + first] = source[:first]
                if first < length:
                    self._data[:length - first] = source[first:]
            self._write = (self._write + length) % self.capacity
            self._size += length
            return True

    def drain(self, target: BinaryIO) -> int:
        """Write and flush the queued snapshot; preserve bytes not accepted by write."""
        with self._consumer:
            with self._state:
                if self._data.closed:
                    raise ValueError("ring is closed")
                remaining = self._size
            total = 0
            while remaining:
                span = min(remaining, self.capacity - self._read)
                with memoryview(self._data) as storage, storage[self._read:self._read + span] as part:
                    wrote = target.write(part)
                if wrote is None or wrote == 0:
                    raise BlockingIOError("SSE output made no progress")
                if not 0 < wrote <= span:
                    raise OSError("SSE output returned an invalid write count")
                with self._state:
                    self._read = (self._read + wrote) % self.capacity
                    self._size -= wrote
                remaining -= wrote
                total += wrote
            if total:
                target.flush()
            return total

    def flush_frame(self, target: BinaryIO, frame: bytes) -> None:
        """Stage a frame and flush it immediately, without capping SSE frame size."""
        with memoryview(frame) as source:
            for offset in range(0, len(source), self.capacity):
                part = source[offset:offset + self.capacity]
                try:
                    if not self.try_write(part):
                        self.drain(target)
                        if not self.try_write(part):
                            raise BufferError("SSE ring is full after draining")
                    self.drain(target)
                finally:
                    part.release()


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_sse_ring_buffer.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_155_OK: pinned SSE staging, wraparound, and backpressure verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
