"""Owned aligned native buffers and explicit endian-aware scalar struct layouts."""
from __future__ import annotations

import ctypes
import struct
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BufferError_(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


def _nonnegative(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BufferError_("INVALID_INPUT", f"{name} must be a nonnegative integer")


def _alignment(value: int) -> None:
    _nonnegative("alignment", value)
    if value == 0 or value & (value - 1):
        raise BufferError_("ALIGNMENT", "alignment must be a positive power of two")


def _align(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) & -alignment


def _bytes(data: bytes | bytearray | memoryview) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise BufferError_("INVALID_INPUT", "data must be bytes, bytearray or memoryview")
    return bytes(data)


class ByteBuffer:
    """Fixed-size zero-initialized allocation; exported views retain its backing store.

    address is available for native FFI while this buffer or an exported view is
    alive. External pointer users remain responsible for obeying these bounds.
    """

    def __init__(self, size: int, alignment: int = 8):
        _nonnegative("size", size)
        _alignment(alignment)
        self.size = size
        self.alignment = alignment
        self._storage = ctypes.create_string_buffer(max(1, size + alignment - 1))
        base = ctypes.addressof(self._storage)
        self.address = _align(base, alignment)
        start = self.address - base
        self._view = memoryview(self._storage).cast("B")[start:start + size]

    def _span(self, offset: int, size: int) -> slice:
        _nonnegative("offset", offset)
        _nonnegative("size", size)
        if offset > self.size or size > self.size - offset:
            raise BufferError_("BOUNDS", f"range [{offset}, {offset + size}) exceeds {self.size} bytes")
        return slice(offset, offset + size)

    def read(self, offset: int, size: int) -> bytes:
        return bytes(self._view[self._span(offset, size)])

    def write(self, offset: int, data: bytes | bytearray | memoryview) -> None:
        raw = _bytes(data)
        self._view[self._span(offset, len(raw))] = raw

    def view(self, offset: int = 0, size: int | None = None) -> memoryview:
        _nonnegative("offset", offset)
        return self._view[self._span(offset, self.size - offset if size is None else size)]


@dataclass(frozen=True)
class Field:
    name: str
    format: str
    offset: int
    size: int


class StructLayout:
    """Natural scalar alignment, explicit field offsets and zeroed tail/inter-field padding."""

    def __init__(self, fields: Iterable[tuple[str, str]], *,
                 byteorder: str = "<", alignment: int | None = None):
        if byteorder not in ("<", ">", "="):
            raise BufferError_("LAYOUT", "byteorder must be '<', '>' or '='")
        result = []
        names = set()
        cursor, natural = 0, 1
        for name, format_ in fields:
            if not isinstance(name, str) or not name.isidentifier() or name in names:
                raise BufferError_("LAYOUT", "field names must be distinct identifiers")
            if not isinstance(format_, str) or format_ not in tuple("bBhHiIlLqQfd?"):
                raise BufferError_("LAYOUT", f"unsupported scalar format {format_!r}")
            size = struct.calcsize(byteorder + format_)
            cursor = _align(cursor, size)
            result.append(Field(name, format_, cursor, size))
            names.add(name)
            cursor += size
            natural = max(natural, size)
        if not result:
            raise BufferError_("LAYOUT", "layout must contain at least one scalar field")
        if alignment is None:
            alignment = natural
        _alignment(alignment)
        if alignment < natural:
            raise BufferError_("ALIGNMENT", "struct alignment cannot be smaller than field alignment")
        self.fields = tuple(result)
        self.byteorder = byteorder
        self.alignment = alignment
        self.size = _align(cursor, alignment)

    def pack(self, values: Mapping[str, object]) -> bytes:
        if not isinstance(values, Mapping) or set(values) != {field.name for field in self.fields}:
            raise BufferError_("PACK", "values must contain exactly the layout's named fields")
        raw = bytearray(self.size)
        for field in self.fields:
            try:
                struct.pack_into(self.byteorder + field.format, raw, field.offset, values[field.name])
            except (struct.error, OverflowError) as error:
                raise BufferError_("PACK", f"invalid value for {field.name}: {error}") from error
        return bytes(raw)

    def unpack(self, data: bytes | bytearray | memoryview) -> dict[str, object]:
        raw = _bytes(data)
        if len(raw) != self.size:
            raise BufferError_("SIZE", f"struct requires exactly {self.size} bytes")
        return {field.name: struct.unpack_from(self.byteorder + field.format, raw, field.offset)[0]
                for field in self.fields}

    def _target(self, buffer: ByteBuffer, offset: int) -> None:
        if not isinstance(buffer, ByteBuffer):
            raise BufferError_("INVALID_INPUT", "target must be ByteBuffer")
        buffer._span(offset, self.size)
        if (buffer.address + offset) % self.alignment:
            raise BufferError_("ALIGNMENT", f"struct address must align to {self.alignment} bytes")

    def pack_into(self, buffer: ByteBuffer, offset: int, values: Mapping[str, object]) -> None:
        self._target(buffer, offset)
        buffer.write(offset, self.pack(values))

    def unpack_from(self, buffer: ByteBuffer, offset: int = 0) -> dict[str, object]:
        self._target(buffer, offset)
        return self.unpack(buffer.read(offset, self.size))


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "test_whisp_091_buffers.py"), "-q"])
    if result == 0:
        print("WHISP_091_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
