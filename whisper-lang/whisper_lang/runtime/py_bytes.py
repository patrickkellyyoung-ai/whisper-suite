"""WHISP-412: Whisper `Bytes` <-> Python `bytes`/`bytearray`/`memoryview` bridge.

Whisper's immutable Bytes value is ``vm.bytes_bits.BytesSlice``;
the v1 marshal layer uses its ``WBytes`` bytes subclass. This bridge
converts among those, plain ``bytes``, mutable ``bytearray`` and
``memoryview`` with explicit sharing semantics:

* ``bytes`` / ``BytesSlice`` inputs are shared by reference —
  ``result.data is source`` — never copied.
* ``bytearray`` inputs are snapshotted (the source stays mutable, so
  sharing it into an immutable value would be a lie).
* ``borrow_mutable`` hands Whisper a write-through
  :class:`BytesView` over a ``bytearray``/``memoryview``: writes land
  in the original buffer until ``release()`` (or context exit).
"""
from __future__ import annotations

from dataclasses import dataclass

from whisper_lang.runtime.py_marshal import WBytes
from whisper_lang.vm.bytes_bits import BytesSlice


class BytesBridgeError(ValueError):
    pass


@dataclass(frozen=True)
class BytesInterop:
    value: BytesSlice
    copied: bool
    source_kind: str  # bytes | bytearray | memoryview | BytesSlice | WBytes | list


def _describe_source(data) -> tuple[bytes, bool, str]:
    """Return (bytes_payload, copied, kind) applying sharing rules."""
    if isinstance(data, BytesSlice):
        return data.data, False, "BytesSlice"
    if isinstance(data, WBytes):
        return bytes(data), True, "WBytes"
    if isinstance(data, bytes):
        return data, False, "bytes"
    if isinstance(data, bytearray):
        return bytes(data), True, "bytearray"
    if isinstance(data, memoryview):
        if data.format not in ("B", None) and data.format != "b":
            raise BytesBridgeError(
                f"memoryview format {data.format!r} is not byte-oriented; "
                f"cast it to 'B' first")
        if data.ndim != 1:
            data = data.reshape(-1)
        return data.tobytes(), True, "memoryview"
    if isinstance(data, (list, tuple)):
        for i, item in enumerate(data):
            if not isinstance(item, int) or isinstance(item, bool) \
                    or not (0 <= item <= 255):
                raise BytesBridgeError(
                    f"list element {i} must be an int in 0..255, got {item!r}")
        return bytes(data), True, "list"
    raise BytesBridgeError(
        f"expected bytes/bytearray/memoryview/BytesSlice/list[int], "
        f"got {type(data).__name__}")


def to_whisper_bytes(data) -> BytesSlice:
    """Python bytes-like -> Whisper BytesSlice (shared where safe)."""
    payload, _copied, _kind = _describe_source(data)
    if isinstance(data, BytesSlice):
        return data
    return BytesSlice(payload)


def to_whisper_bytes_result(data) -> BytesInterop:
    payload, copied, kind = _describe_source(data)
    value = data if isinstance(data, BytesSlice) else BytesSlice(payload)
    return BytesInterop(value, copied, kind)


def from_whisper_bytes(value) -> bytes:
    """Whisper BytesSlice/WBytes/bytes -> plain Python ``bytes``.

    For ``BytesSlice`` the stored bytes object itself is returned
    (identity-shared, still immutable), never a copy.
    """
    if isinstance(value, BytesSlice):
        return value.data
    if isinstance(value, WBytes):
        return bytes(value)
    if isinstance(value, bytes):
        return value
    raise BytesBridgeError(
        f"expected Whisper BytesSlice/WBytes/bytes, got {type(value).__name__}")


def slice_bytes(value, start: int | None = None, stop: int | None = None) -> BytesSlice:
    data = from_whisper_bytes(value)
    return BytesSlice(data[start:stop])


def join_bytes(parts) -> BytesSlice:
    chunks = []
    for i, part in enumerate(parts):
        try:
            chunks.append(from_whisper_bytes(part))
        except BytesBridgeError as exc:
            raise BytesBridgeError(f"part {i}: {exc}") from exc
    return BytesSlice(b"".join(chunks))


class BytesView:
    """Write-through mutable view over a bytearray/memoryview buffer."""

    def __init__(self, buffer):
        if isinstance(buffer, bytearray):
            self._view = memoryview(buffer)
            self._kind = "bytearray"
        elif isinstance(buffer, memoryview):
            if buffer.readonly:
                raise BytesBridgeError(
                    "cannot borrow a read-only memoryview mutably; "
                    "borrow over a bytearray instead")
            if buffer.ndim != 1:
                buffer = buffer.reshape(-1)
            self._view = buffer
            self._kind = "memoryview"
        else:
            raise BytesBridgeError(
                f"expected bytearray or mutable memoryview, got {type(buffer).__name__}")
        self._released = False

    def _check(self):
        if self._released:
            raise BytesBridgeError("BytesView has been released")

    def __len__(self):
        self._check()
        return len(self._view)

    def __getitem__(self, key):
        self._check()
        result = self._view[key]
        return result.tobytes() if isinstance(key, slice) else result

    def __setitem__(self, key, value):
        self._check()
        if isinstance(key, slice):
            payload, _, _ = _describe_source(value) \
                if not isinstance(value, (BytesSlice, WBytes)) else \
                (from_whisper_bytes(value), False, "bytes")
            if len(payload) != len(range(*key.indices(len(self._view)))):
                raise BytesBridgeError(
                    f"slice assignment of {len(payload)} bytes does not match "
                    f"the {len(range(*key.indices(len(self._view))))}-byte slice "
                    f"(resizing a borrowed buffer is not allowed)")
            self._view[key] = payload
        else:
            if not isinstance(value, int) or isinstance(value, bool) \
                    or not (0 <= value <= 255):
                raise BytesBridgeError(
                    f"byte value must be an int in 0..255, got {value!r}")
            self._view[key] = value

    def write(self, offset: int, data) -> int:
        """Write ``data`` at ``offset``; returns bytes written."""
        self._check()
        payload = from_whisper_bytes(data) if isinstance(
            data, (BytesSlice, WBytes)) else _describe_source(data)[0]
        if offset < 0 or offset + len(payload) > len(self._view):
            raise BytesBridgeError(
                f"write of {len(payload)} bytes at offset {offset} exceeds "
                f"buffer length {len(self._view)}")
        self._view[offset:offset + len(payload)] = payload
        return len(payload)

    def to_whisper(self) -> BytesSlice:
        self._check()
        return BytesSlice(self._view.tobytes())

    def hex(self) -> str:
        self._check()
        return self._view.tobytes().hex()

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._view.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def borrow_mutable(buffer) -> BytesView:
    return BytesView(buffer)


__all__ = [
    "BytesBridgeError", "BytesInterop", "BytesView", "to_whisper_bytes",
    "to_whisper_bytes_result", "from_whisper_bytes", "slice_bytes",
    "join_bytes", "borrow_mutable",
]
