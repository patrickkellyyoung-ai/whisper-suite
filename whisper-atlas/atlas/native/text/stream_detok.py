"""Incrementally detokenize UTF-8 bytes and typed GGUF byte pieces."""
from __future__ import annotations

import codecs
import re
import sys
from pathlib import Path

_BYTE_PIECE = re.compile(r"<0x([0-9a-fA-F]{2})>")


class StreamingDetokenizer:
    """Keep the unfinished UTF-8 suffix for one token stream.

    An actually malformed sequence is replaced; an incomplete sequence is
    held until a byte arrives, a literal boundary occurs, or the stream ends.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._finished = False

    def _ensure_open(self) -> None:
        if self._finished:
            raise ValueError("detokenizer has already been finished")

    @property
    def pending(self) -> bytes:
        return self._decoder.getstate()[0]

    def push_bytes(self, data: bytes) -> str:
        self._ensure_open()
        return self._decoder.decode(data, final=False)

    def push_piece(self, piece: str, *, byte_fallback: bool = False) -> str:
        self._ensure_open()
        if not isinstance(piece, str):
            raise TypeError("token piece must be a string")
        if byte_fallback:
            match = _BYTE_PIECE.fullmatch(piece)
            if match is None:
                raise ValueError(f"invalid GGUF byte piece: {piece!r}")
            return self.push_bytes(bytes.fromhex(match[1]))
        if not piece:
            return ""
        return self.boundary() + piece

    def boundary(self) -> str:
        """Close a byte run before inserting or skipping a non-byte token."""
        self._ensure_open()
        return self._decoder.decode(b"", final=True)

    def finish(self) -> str:
        if self._finished:
            return ""
        tail = self.boundary()
        self._finished = True
        return tail


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_stream_detok.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_084_OK: UTF-8 token boundaries, GGUF pieces, and finalization verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
