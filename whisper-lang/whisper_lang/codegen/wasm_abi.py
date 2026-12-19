"""WHISP-639: WASM memory & string passing ABI (alloc/dealloc exports).

Host-side model of the linear-memory ABI a compiled Whisper module
exposes to JS/other WASM hosts:

* :class:`LinearMemory` - page-grown (64 KiB pages) byte memory with
  bounds-checked reads/writes; out-of-bounds access raises
  :class:`MemoryTrap`, mirroring a WASM trap.
* :class:`Allocator` - 8-aligned bump allocator with a free list
  (exact-size reuse, larger-block splitting), double-free and
  wild-free detection, and automatic memory growth up to a page cap.
* String/byte passing in the usual ``(ptr, len)`` convention:
  ``write_string``/``read_string`` (UTF-8), null-terminated C strings,
  and raw bytes - every access bounds-checked.
* :meth:`WasmModule.exports` / :meth:`WasmModule.call_export` expose
  the ``alloc``/``dealloc``/``write_string``/... surface by name with
  i32 argument validation, the way a JS host would call them.

Allocator bookkeeping is host-side (a real guest keeps its free list
in linear memory); the observable contract - alignment, reuse,
traps, growth limits - is identical.
"""
from __future__ import annotations

import struct
from typing import Optional

__all__ = [
    "LinearMemory", "Allocator", "WasmModule", "MemoryTrap", "AbiError",
    "PAGE_SIZE",
]

PAGE_SIZE = 65536
_I32_MAX = 2**31 - 1


class AbiError(RuntimeError):
    pass


class MemoryTrap(RuntimeError):
    def __init__(self, address: int, size: int, bound: int):
        super().__init__(
            f"out of bounds memory access at {address} (size {size}, bound {bound})")
        self.address = address
        self.size = size
        self.bound = bound


class LinearMemory:
    def __init__(self, initial_pages: int = 1, max_pages: int = 256):
        if initial_pages < 1:
            raise AbiError(f"initial_pages must be >= 1, got {initial_pages}")
        if max_pages < initial_pages:
            raise AbiError("max_pages must be >= initial_pages")
        self.max_pages = max_pages
        self._data = bytearray(initial_pages * PAGE_SIZE)

    @property
    def pages(self) -> int:
        return len(self._data) // PAGE_SIZE

    @property
    def size(self) -> int:
        return len(self._data)

    def grow(self, delta_pages: int) -> int:
        """Grow by delta pages; returns the previous page count.
        Raises AbiError if the cap would be exceeded."""
        if delta_pages < 0:
            raise AbiError("cannot shrink linear memory")
        previous = self.pages
        if previous + delta_pages > self.max_pages:
            raise AbiError(
                f"memory growth to {previous + delta_pages} pages exceeds cap {self.max_pages}")
        self._data.extend(b"\x00" * (delta_pages * PAGE_SIZE))
        return previous

    def _check(self, addr: int, size: int):
        if addr < 0 or size < 0 or addr + size > len(self._data):
            raise MemoryTrap(addr, size, len(self._data))

    def read(self, addr: int, size: int) -> bytes:
        self._check(addr, size)
        return bytes(self._data[addr:addr + size])

    def write(self, addr: int, data: bytes) -> None:
        self._check(addr, len(data))
        self._data[addr:addr + len(data)] = data

    def read_u32(self, addr: int) -> int:
        return struct.unpack("<I", self.read(addr, 4))[0]

    def write_u32(self, addr: int, value: int) -> None:
        self.write(addr, struct.pack("<I", value & 0xFFFFFFFF))

    def read_u64(self, addr: int) -> int:
        return struct.unpack("<Q", self.read(addr, 8))[0]

    def write_u64(self, addr: int, value: int) -> None:
        self.write(addr, struct.pack("<Q", value & 0xFFFFFFFFFFFFFFFF))


class Allocator:
    """8-aligned bump allocator with free-list reuse over LinearMemory."""

    def __init__(self, memory: LinearMemory, alignment: int = 8):
        if alignment < 1 or alignment & (alignment - 1):
            raise AbiError(f"alignment must be a power of two, got {alignment}")
        self.memory = memory
        self.alignment = alignment
        self._bump = 0
        self._live: dict = {}          # ptr -> size (requested)
        self._free: dict = {}          # size -> [ptr]

    def _align_up(self, n: int) -> int:
        return ((n + self.alignment - 1) // self.alignment) * self.alignment

    def alloc(self, size: int) -> int:
        if size < 0:
            raise AbiError(f"alloc size must be >= 0, got {size}")
        need = max(self._align_up(size), self.alignment) if size else self.alignment
        need = max(need, self.alignment)
        # exact-size free block first
        bucket = self._free.get(need)
        if bucket:
            ptr = bucket.pop()
            self._live[ptr] = size
            return ptr
        # split a larger free block
        for block_size in sorted(self._free):
            if block_size > need and self._free[block_size]:
                ptr = self._free[block_size].pop()
                rest = block_size - need
                if rest >= self.alignment:
                    self._free.setdefault(rest, []).append(ptr + need)
                self._live[ptr] = size
                return ptr
        # bump, growing memory as needed
        if self._bump + need > self.memory.size:
            pages_needed = -(-(self._bump + need - self.memory.size) // PAGE_SIZE)
            self.memory.grow(pages_needed)   # AbiError if over cap
        ptr = self._bump
        self._bump += need
        self._live[ptr] = size
        return ptr

    def dealloc(self, ptr: int, size: int) -> None:
        if ptr not in self._live:
            raise AbiError(f"dealloc of unknown or already-freed pointer {ptr}")
        if self._live[ptr] != size:
            raise AbiError(
                f"dealloc size mismatch for ptr {ptr}: live={self._live[ptr]} got={size}")
        del self._live[ptr]
        block = max(self._align_up(size), self.alignment) if size else self.alignment
        self._free.setdefault(block, []).append(ptr)

    def live_allocations(self) -> int:
        return len(self._live)

    def live_bytes(self) -> int:
        return sum(self._live.values())

    def is_live(self, ptr: int) -> bool:
        return ptr in self._live


class WasmModule:
    """Guest module facade: memory + allocator + named exports."""

    def __init__(self, initial_pages: int = 1, max_pages: int = 256,
                 alignment: int = 8):
        self.memory = LinearMemory(initial_pages, max_pages)
        self.allocator = Allocator(self.memory, alignment)

    # -- raw allocator exports --
    def alloc(self, size: int) -> int:
        return self.allocator.alloc(int(size))

    def dealloc(self, ptr: int, size: int) -> None:
        self.allocator.dealloc(int(ptr), int(size))

    # -- string passing --
    def write_string(self, text: str) -> tuple:
        data = str(text).encode("utf-8")
        ptr = self.alloc(len(data))
        if data:
            self.memory.write(ptr, data)
        return ptr, len(data)

    def read_string(self, ptr: int, length: int) -> str:
        raw = self.memory.read(int(ptr), int(length))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AbiError(f"invalid UTF-8 at ptr {ptr} len {length}: {exc}") from exc

    def write_cstring(self, text: str) -> int:
        data = str(text).encode("utf-8") + b"\x00"
        ptr = self.alloc(len(data))
        self.memory.write(ptr, data)
        return ptr

    def read_cstring(self, ptr: int) -> str:
        data = bytearray()
        addr = int(ptr)
        while True:
            byte = self.memory.read(addr, 1)
            if byte == b"\x00":
                break
            data.extend(byte)
            addr += 1
        try:
            return bytes(data).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AbiError(f"invalid UTF-8 in C string at ptr {ptr}: {exc}") from exc

    # -- bytes passing --
    def write_bytes(self, data: bytes) -> tuple:
        raw = bytes(data)
        ptr = self.alloc(len(raw))
        if raw:
            self.memory.write(ptr, raw)
        return ptr, len(raw)

    def read_bytes(self, ptr: int, length: int) -> bytes:
        return self.memory.read(int(ptr), int(length))

    def free_string(self, ptr: int, length: int) -> None:
        self.dealloc(ptr, length)

    # -- exports surface --
    def exports(self) -> dict:
        return {
            "memory": ("memory", self.memory),
            "alloc": ("(i32) -> i32", self.alloc),
            "dealloc": ("(i32, i32) -> ()", self.dealloc),
            "write_string": ("(ptr, len) -> (ptr, len) [host helper]", self.write_string),
            "read_string": ("(i32, i32) -> str [host helper]", self.read_string),
            "write_bytes": ("(ptr, len) -> (ptr, len) [host helper]", self.write_bytes),
            "read_bytes": ("(i32, i32) -> bytes [host helper]", self.read_bytes),
        }

    def call_export(self, name: str, *args):
        """Host-side dispatch mimicking a JS host calling an i32 export."""
        table = self.exports()
        if name not in table:
            raise AbiError(f"unknown export {name!r}; have {sorted(table)}")
        fn = table[name][1]
        checked = []
        for a in args:
            if isinstance(a, bool) or not isinstance(a, int):
                raise AbiError(f"export {name}: i32 argument expected, got {a!r}")
            if a < 0 or a > _I32_MAX:
                raise AbiError(f"export {name}: i32 argument out of range: {a}")
            checked.append(a)
        return fn(*checked)

    def stats(self) -> dict:
        return {
            "pages": self.memory.pages,
            "memory_bytes": self.memory.size,
            "live_allocations": self.allocator.live_allocations(),
            "live_bytes": self.allocator.live_bytes(),
            "bump_offset": self.allocator._bump,
        }
