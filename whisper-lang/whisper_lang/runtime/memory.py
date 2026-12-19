"""Deterministic managed references, lexical regions, allocation stats and leak reports."""
from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_REFERENCE_KEY = object()


class MemoryError_(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class AllocationInfo:
    id: int
    label: str
    size: int
    references: int


@dataclass(frozen=True)
class AllocationStats:
    allocated: int
    freed: int
    live_objects: int
    live_references: int
    live_bytes: int
    peak_bytes: int


@dataclass
class _Allocation:
    value: object
    label: str
    size: int
    references: int
    finalizer: Callable[[object], None] | None


class HeapRef:
    """One owned managed reference; retain returns a distinct owned reference."""

    def __init__(self, tracker: MemoryTracker, allocation_id: int, *, _key: object = None):
        if _key is not _REFERENCE_KEY:
            raise MemoryError_("INVALID_HANDLE", "references must be allocated or retained by the tracker")
        self._tracker = tracker
        self._id = allocation_id
        self._released = False

    @property
    def id(self) -> int:
        return self._id

    def get(self) -> object:
        with self._tracker._lock:
            return self._tracker._record(self).value

    def retain(self) -> HeapRef:
        with self._tracker._lock:
            record = self._tracker._record(self)
            record.references += 1
            return HeapRef(self._tracker, self.id, _key=_REFERENCE_KEY)

    def release(self) -> None:
        self._tracker._release(self)

    def _scope_release(self) -> None:
        self._tracker._release(self, scope_cleanup=True)


class MemoryTracker:
    """Tracks managed ownership, not arbitrary Python aliases or cyclic object graphs.

    Byte statistics use an explicit allocator size or sys.getsizeof's shallow
    size. Regions release their own initial references; retained references
    intentionally survive region exit and appear in leak reports.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._records: dict[int, _Allocation] = {}
        self._next_id = 1
        self._allocated = self._freed = self._bytes = self._peak = 0

    def _record(self, reference: HeapRef) -> _Allocation:
        if reference._released or reference.id not in self._records:
            raise MemoryError_("USE_AFTER_RELEASE", f"allocation {reference.id} reference is released")
        return self._records[reference.id]

    def allocate(self, value: object, *, size: int | None = None, label: str = "",
                 finalizer: Callable[[object], None] | None = None) -> HeapRef:
        if size is None:
            size = sys.getsizeof(value)
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise MemoryError_("INVALID_INPUT", "allocation size must be a nonnegative integer")
        if not isinstance(label, str) or (finalizer is not None and not callable(finalizer)):
            raise MemoryError_("INVALID_INPUT", "label must be a string and finalizer must be callable")
        with self._lock:
            allocation_id = self._next_id
            self._next_id += 1
            self._records[allocation_id] = _Allocation(value, label, size, 1, finalizer)
            self._allocated += 1
            self._bytes += size
            self._peak = max(self._peak, self._bytes)
            return HeapRef(self, allocation_id, _key=_REFERENCE_KEY)

    def _release(self, reference: HeapRef, *, scope_cleanup: bool = False) -> None:
        with self._lock:
            if reference._released:
                if scope_cleanup:
                    return
                raise MemoryError_("DOUBLE_RELEASE", f"allocation {reference.id} already released")
            record = self._record(reference)
            reference._released = True
            record.references -= 1
            if record.references:
                return
            del self._records[reference.id]
            self._freed += 1
            self._bytes -= record.size
        if record.finalizer is not None:
            record.finalizer(record.value)

    @property
    def stats(self) -> AllocationStats:
        with self._lock:
            return AllocationStats(self._allocated, self._freed, len(self._records),
                                   sum(record.references for record in self._records.values()),
                                   self._bytes, self._peak)

    def leaks(self) -> tuple[AllocationInfo, ...]:
        with self._lock:
            return tuple(AllocationInfo(key, value.label, value.size, value.references)
                         for key, value in self._records.items())

    def assert_no_leaks(self) -> None:
        leaks = self.leaks()
        if leaks:
            description = ", ".join(f"{item.id}:{item.label} ({item.references} refs)" for item in leaks)
            raise MemoryError_("LEAK_DETECTED", f"retained managed allocations: {description}")

    def scope(self, label: str = "") -> MemoryRegion:
        return MemoryRegion(self, label)


class MemoryRegion:
    """Lexical initial-reference owner; ExitStack runs every finalizer on failure."""

    def __init__(self, tracker: MemoryTracker, label: str):
        if not isinstance(label, str):
            raise MemoryError_("INVALID_INPUT", "region label must be a string")
        self._tracker = tracker
        self.label = label
        self._stack = ExitStack()
        self._active = self._closed = False

    def __enter__(self) -> MemoryRegion:
        if self._active or self._closed:
            raise MemoryError_("REGION_STATE", "region cannot be reentered")
        self._active = True
        return self

    def allocate(self, value: object, *, size: int | None = None, label: str = "",
                 finalizer: Callable[[object], None] | None = None) -> HeapRef:
        if not self._active:
            raise MemoryError_("REGION_STATE", "allocations require an active region")
        if not isinstance(label, str):
            raise MemoryError_("INVALID_INPUT", "allocation label must be a string")
        reference = self._tracker.allocate(value, size=size, label=label or self.label, finalizer=finalizer)
        self._stack.callback(reference._scope_release)
        return reference

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if not self._active:
            raise MemoryError_("REGION_STATE", "region is not active")
        self._active = False
        self._closed = True
        return self._stack.__exit__(exc_type, exc_value, traceback)


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "test_whisp_079_memory.py"), "-q"])
    if result == 0:
        print("WHISP_079_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
