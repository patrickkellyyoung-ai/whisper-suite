"""GPU buffer pool with zero-reallocation weight residency (ATLAS3-034).

Buffers are grouped into power-of-two size classes. ``acquire`` takes a buffer
from the matching class's free list and only calls the backend to create one
when that list is empty. ``release`` returns it to the free list. After a
warm-up pass, steady-state inference therefore performs no GPU allocations.

Weights are *pinned* by name. ``pin`` uploads bytes into a pooled buffer and
keeps it resident until ``unpin``. Re-pinning the same name with the same size
class rewrites the existing buffer rather than allocating a new one.

The pool talks to a ``Backend`` with three calls: ``create(size)``,
``write(handle, data)`` and ``destroy(handle)``. ``WgpuBackend`` implements them
on a real wgpu device. Tests also use a counting fake, so the pool logic is
checked without depending on the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

MIN_CLASS_BYTES = 256  # smallest buffer size class


class PoolError(RuntimeError):
    """Raised for invalid sizes, unknown handles or double releases."""


def size_class(nbytes: int) -> int:
    """Smallest power of two >= nbytes, floored at MIN_CLASS_BYTES."""
    if nbytes < 0:
        raise PoolError("size must be non-negative")
    cls = MIN_CLASS_BYTES
    while cls < nbytes:
        cls <<= 1
    return cls


class Backend(Protocol):
    def create(self, size: int) -> Any: ...
    def write(self, handle: Any, data: bytes) -> None: ...
    def destroy(self, handle: Any) -> None: ...


@dataclass
class _Entry:
    handle: Any
    size: int           # size class in bytes
    in_use: bool = False


@dataclass
class PoolStats:
    created: int = 0
    reused: int = 0
    destroyed: int = 0
    pinned: int = 0
    resident_bytes: int = 0


@dataclass
class _Pinned:
    entry: _Entry
    nbytes: int


class BufferPool:
    def __init__(self, backend: Backend) -> None:
        self._backend = backend
        self._free: dict[int, list[_Entry]] = {}
        self._entries: dict[int, _Entry] = {}   # id(handle) -> entry
        self._pinned: dict[str, _Pinned] = {}
        self.stats = PoolStats()

    # ---- transient buffers ------------------------------------------------

    def acquire(self, nbytes: int) -> _Entry:
        cls = size_class(nbytes)
        free = self._free.get(cls)
        if free:
            entry = free.pop()
            entry.in_use = True
            self.stats.reused += 1
            return entry
        handle = self._backend.create(cls)
        entry = _Entry(handle=handle, size=cls, in_use=True)
        self._entries[id(handle)] = entry
        self.stats.created += 1
        return entry

    def release(self, entry: _Entry) -> None:
        if not entry.in_use:
            raise PoolError("buffer released twice")
        if self._entries.get(id(entry.handle)) is not entry:
            raise PoolError("buffer does not belong to this pool")
        entry.in_use = False
        self._free.setdefault(entry.size, []).append(entry)

    # ---- resident weights -------------------------------------------------

    def pin(self, name: str, data: bytes) -> _Entry:
        if not name:
            raise PoolError("weight name is required")
        nbytes = len(data)
        cls = size_class(nbytes)
        current = self._pinned.get(name)
        if current is not None and current.entry.size == cls:
            self._backend.write(current.entry.handle, data)
            self.stats.resident_bytes += nbytes - current.nbytes
            current.nbytes = nbytes
            return current.entry
        if current is not None:
            self.unpin(name)
        entry = self.acquire(nbytes)
        self._backend.write(entry.handle, data)
        self._pinned[name] = _Pinned(entry=entry, nbytes=nbytes)
        self.stats.pinned += 1
        self.stats.resident_bytes += nbytes
        return entry

    def unpin(self, name: str) -> None:
        pinned = self._pinned.pop(name, None)
        if pinned is None:
            raise PoolError(f"weight {name!r} is not pinned")
        self.stats.resident_bytes -= pinned.nbytes
        self.stats.pinned -= 1
        self.release(pinned.entry)

    def is_pinned(self, name: str) -> bool:
        return name in self._pinned

    def handle_for(self, name: str) -> Any:
        if name not in self._pinned:
            raise PoolError(f"weight {name!r} is not pinned")
        return self._pinned[name].entry.handle

    def free_count(self, size: int | None = None) -> int:
        if size is None:
            return sum(len(v) for v in self._free.values())
        return len(self._free.get(size_class(size), []))

    def trim(self) -> int:
        """Destroy every free buffer. Returns the number destroyed."""
        destroyed = 0
        for cls, entries in list(self._free.items()):
            for entry in entries:
                self._backend.destroy(entry.handle)
                self._entries.pop(id(entry.handle), None)
                destroyed += 1
            self._free[cls] = []
        self.stats.destroyed += destroyed
        return destroyed


class WgpuBackend:
    """Real GPU backend on a wgpu device."""

    def __init__(self, device: Any) -> None:
        import wgpu  # noqa: PLC0415 - only needed for the GPU path
        self._device = device
        self._usage = (wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
                       | wgpu.BufferUsage.COPY_SRC)

    def create(self, size: int) -> Any:
        return self._device.create_buffer(size=size, usage=self._usage)

    def write(self, handle: Any, data: bytes) -> None:
        self._device.queue.write_buffer(handle, 0, data)

    def destroy(self, handle: Any) -> None:
        handle.destroy()


def open_wgpu_backend() -> WgpuBackend:
    import wgpu  # noqa: PLC0415
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    return WgpuBackend(adapter.request_device_sync())
