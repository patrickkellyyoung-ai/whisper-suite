"""Incremental UTF-8 decoder with byte-fallback tokens (ATLAS-090).

Partial multi-byte sequences stay in the buffer. A chunk never emits
U+FFFD for a character that is still incomplete. ``<0xHH>`` tokens are
the byte-fallback form used by BPE tokenizers.
"""
from __future__ import annotations

import re
import sys
from typing import Optional, Sequence

_BYTE_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class StreamDecodeError(ValueError):
    pass


def _complete_prefix(buf: bytes) -> int:
    """Return how many leading bytes form complete UTF-8 characters."""
    i = 0
    n = len(buf)
    while i < n:
        b = buf[i]
        if b < 0x80:
            need = 1
        elif 0xC2 <= b <= 0xDF:
            need = 2
        elif 0xE0 <= b <= 0xEF:
            need = 3
        elif 0xF0 <= b <= 0xF4:
            need = 4
        else:
            # Illegal lead byte. Emit it as one replacement unit so the
            # stream can move forward instead of stalling forever.
            return i + 1
        if i + need > n:
            return i
        chunk = buf[i:i + need]
        try:
            chunk.decode("utf-8")
        except UnicodeDecodeError:
            return i + 1
        i += need
    return i


class StreamDecoder:
    def __init__(self) -> None:
        self._buf = bytearray()

    @property
    def pending(self) -> bytes:
        return bytes(self._buf)

    def push_bytes(self, data: bytes) -> str:
        if not isinstance(data, (bytes, bytearray)):
            raise StreamDecodeError("push_bytes expects bytes")
        self._buf.extend(data)
        take = _complete_prefix(bytes(self._buf))
        ready = bytes(self._buf[:take])
        del self._buf[:take]
        return ready.decode("utf-8", errors="replace")

    def push_token(self, token: str) -> str:
        if not isinstance(token, str):
            raise StreamDecodeError("token must be a string")
        match = _BYTE_TOKEN.match(token)
        if match:
            return self.push_bytes(bytes([int(match.group(1), 16)]))
        # A plain token is already Unicode. Flush any pending bytes first
        # so earlier fallback bytes are not glued onto this text.
        flushed = self.flush(final=False)
        return flushed + token

    def flush(self, final: bool = True) -> str:
        if not self._buf:
            return ""
        if not final:
            take = _complete_prefix(bytes(self._buf))
            ready = bytes(self._buf[:take])
            del self._buf[:take]
            return ready.decode("utf-8")
        text = bytes(self._buf).decode("utf-8", errors="replace")
        self._buf.clear()
        return text


def _self_test() -> None:
    text = "héllo 😀"
    raw = text.encode("utf-8")
    dec = StreamDecoder()
    parts = []
    for i in range(len(raw)):
        piece = dec.push_bytes(raw[i:i + 1])
        assert "\ufffd" not in piece
        parts.append(piece)
    assert dec.pending == b""
    assert "".join(parts) == text

    # An incomplete emoji stays buffered and emits nothing yet.
    hold = StreamDecoder()
    assert hold.push_bytes(raw[-4:-1]) == ""
    assert len(hold.pending) == 3
    assert hold.push_bytes(raw[-1:]) == "😀"

    # Byte-fallback tokens for the same emoji, one byte each.
    fb = StreamDecoder()
    emoji = "😀".encode("utf-8")
    emitted = ""
    for byte in emoji:
        emitted += fb.push_token(f"<0x{byte:02X}>")
    assert emitted == "😀"
    assert fb.pending == b""

    mixed = StreamDecoder()
    assert mixed.push_token("<0x68>") == "h"
    assert mixed.push_token("i") == "i"
    assert mixed.flush() == ""

    try:
        StreamDecoder().push_bytes("nope")  # type: ignore[arg-type]
        raise AssertionError("str must be refused")
    except StreamDecodeError:
        pass
    print("ATLAS_090_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("stream_decode.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
