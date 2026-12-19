"""WHISP-006: source manager for the Whisper (.wh) frontend.

Loads ``.wh`` files (or in-memory text), validates them as strict UTF-8 and maps byte offsets to exact
``(file_id, line, col)`` locations.  Everything later in the pipeline (lexer spans, parser nodes,
diagnostics, the LSP) refers to source by ``Span(file_id, start, end)`` in BYTE offsets and asks this
module to turn them into human positions.

Conventions (fixed, because every later stage depends on them):

* **Offsets are bytes** into the file exactly as stored on disk, UTF-8 BOM included.
* **Lines and columns are 1-based.**  A column counts Unicode code points from the start of the line
  (a tab is one column; no grapheme clustering).  ``byte_col`` and ``utf16_col`` (what LSP clients use)
  are provided alongside.  The BOM, if any, does not occupy a column on line 1.
* **Line terminators** are ``\\n``, ``\\r\\n`` (one terminator) and a lone ``\\r``.  The terminator belongs
  to the line it ends; the offset just past the last byte is a valid position (end of file).
* **Strict UTF-8:** invalid sequences, overlong forms, surrogates and NUL bytes are rejected with the exact
  offset/line/col of the first bad byte, never silently replaced.
* A byte offset in the middle of a multi-byte character is not a position and raises ``SourceError``.

Loading the same path twice returns the same ``file_id`` while the content is unchanged; changed content
gets a NEW ``file_id`` (old spans stay valid against the old text).
"""
from __future__ import annotations

import bisect
import hashlib
import os
import re
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PASS_TOKEN = "WHISP-006 PASS"
EXTENSION = ".wh"
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_BOM = b"\xef\xbb\xbf"
_NEWLINE = re.compile(rb"\r\n|\r|\n")


class SourceError(Exception):
    """A source file could not be loaded or a position is invalid.  Carries where, when known."""

    def __init__(self, code: str, message: str, *, path: Optional[str] = None, offset: Optional[int] = None,
                 line: Optional[int] = None, col: Optional[int] = None):
        where = f"{path}:" if path else ""
        if line is not None:
            where += f"{line}:{col}: "
        elif where:
            where += " "
        super().__init__(f"{where}{message}")
        self.code, self.message, self.path, self.offset, self.line, self.col = code, message, path, offset, line, col


@dataclass(frozen=True, order=True)
class Span:
    """A half-open byte range ``[start, end)`` in one file."""

    file_id: int
    start: int
    end: int

    def __post_init__(self):
        if self.start < 0 or self.end < self.start:
            raise SourceError("SPAN_INVALID", f"invalid span [{self.start}, {self.end})")

    def __len__(self) -> int:
        return self.end - self.start

    @property
    def empty(self) -> bool:
        return self.start == self.end

    def contains(self, offset: int) -> bool:
        return self.start <= offset < self.end

    def join(self, other: "Span") -> "Span":
        if other.file_id != self.file_id:
            raise SourceError("SPAN_CROSS_FILE", "cannot join spans from different files")
        return Span(self.file_id, min(self.start, other.start), max(self.end, other.end))


@dataclass(frozen=True)
class Location:
    file_id: int
    path: str
    offset: int
    line: int          # 1-based
    col: int           # 1-based, Unicode code points
    byte_col: int      # 1-based, bytes
    utf16_col: int     # 1-based, UTF-16 code units (LSP)

    def __str__(self) -> str:
        return f"{self.path}:{self.line}:{self.col}"


class SourceFile:
    """One loaded source: its bytes, decoded text and a line index."""

    def __init__(self, file_id: int, path: str, data: bytes):
        self.file_id = file_id
        self.path = path
        self.data = data
        self.bom_len = len(_BOM) if data.startswith(_BOM) else 0
        self.text = data[self.bom_len:].decode("utf-8")  # validated by the manager before construction
        self.digest = hashlib.sha256(data).hexdigest()
        starts, ends = [self.bom_len], []
        for m in _NEWLINE.finditer(data, self.bom_len):
            ends.append(m.start())
            starts.append(m.end())
        self._line_starts = starts      # byte offset of the first byte of each line
        self._line_text_ends = ends     # byte offset where each line's terminator begins
        self._text_ends = ends + [len(data)]

    # -- sizes
    def __len__(self) -> int:
        return len(self.data)

    @property
    def line_count(self) -> int:
        return len(self._line_starts)

    @property
    def has_wh_extension(self) -> bool:
        return self.path.lower().endswith(EXTENSION)

    # -- offset -> location
    def _check_offset(self, offset: int) -> None:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise SourceError("OFFSET_INVALID", f"offset must be an int, got {offset!r}", path=self.path)
        if offset < 0 or offset > len(self.data):
            raise SourceError("OFFSET_OUT_OF_RANGE", f"offset {offset} is outside the file (0..{len(self.data)})",
                              path=self.path, offset=offset)
        if offset < self.bom_len and offset != 0 and offset != self.bom_len:
            raise SourceError("OFFSET_IN_CHARACTER", f"offset {offset} is inside the byte-order mark",
                              path=self.path, offset=offset)
        if offset < len(self.data) and (self.data[offset] & 0xC0) == 0x80:
            raise SourceError("OFFSET_IN_CHARACTER", f"offset {offset} is in the middle of a multi-byte character",
                              path=self.path, offset=offset)
        if (self.bom_len < offset < len(self.data) and self.data[offset] == 0x0A and self.data[offset - 1] == 0x0D):
            raise SourceError("OFFSET_IN_TERMINATOR", f"offset {offset} is inside a CRLF line terminator",
                              path=self.path, offset=offset)

    def line_of(self, offset: int) -> int:
        """1-based line containing ``offset`` (an offset at a terminator belongs to the line it ends)."""
        self._check_offset(offset)
        return max(bisect.bisect_right(self._line_starts, offset), 1)

    def locate(self, offset: int) -> Location:
        self._check_offset(offset)
        if offset < self.bom_len:  # the BOM is not part of line 1's text
            offset = self.bom_len if offset else 0
        idx = max(bisect.bisect_right(self._line_starts, offset) - 1, 0)
        start = self._line_starts[idx]
        head = self.data[start:offset]
        text = head.decode("utf-8")
        utf16 = sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)
        return Location(self.file_id, self.path, offset, idx + 1, len(text) + 1, len(head) + 1, utf16 + 1)

    def locate_span(self, span: Span) -> tuple:
        self._own(span)
        if span.end > len(self.data):
            raise SourceError("OFFSET_OUT_OF_RANGE", f"span end {span.end} is past end of file {len(self.data)}",
                              path=self.path, offset=span.end)
        return self.locate(span.start), self.locate(span.end)

    # -- location -> offset
    def offset_of(self, line: int, col: int) -> int:
        """Inverse of ``locate`` for code-point columns; ``col`` may be one past the last character of the line."""
        if isinstance(line, bool) or isinstance(col, bool) or not isinstance(line, int) or not isinstance(col, int):
            raise SourceError("POSITION_INVALID", f"line/col must be ints, got {line!r}/{col!r}", path=self.path)
        if not 1 <= line <= self.line_count:
            raise SourceError("POSITION_INVALID", f"line {line} is outside 1..{self.line_count}", path=self.path, line=line, col=col)
        if col < 1:
            raise SourceError("POSITION_INVALID", f"column {col} must be >= 1", path=self.path, line=line, col=col)
        start = self._line_starts[line - 1]
        line_text = self.data[start:self._line_text_ends[line - 1] if line <= len(self._line_text_ends) else len(self.data)]
        chars = line_text.decode("utf-8")
        if col - 1 > len(chars):
            raise SourceError("POSITION_INVALID", f"column {col} is past the end of line {line} ({len(chars) + 1} max)",
                              path=self.path, line=line, col=col)
        return start + len(chars[:col - 1].encode("utf-8"))

    # -- text access
    def line_text(self, line: int) -> str:
        """Line ``line`` (1-based) without its terminator."""
        if isinstance(line, bool) or not isinstance(line, int) or not 1 <= line <= self.line_count:
            raise SourceError("POSITION_INVALID", f"line {line!r} is outside 1..{self.line_count}", path=self.path)
        start = self._line_starts[line - 1]
        return self.data[start:self._text_ends[line - 1]].decode("utf-8")

    def slice(self, span: Span) -> str:
        """Source text covered by ``span``; both ends must fall on character boundaries."""
        self._own(span)
        self._check_offset(span.start)
        self._check_offset(span.end)
        return self.data[span.start:span.end].decode("utf-8")

    def _own(self, span: Span) -> None:
        if span.file_id != self.file_id:
            raise SourceError("SPAN_WRONG_FILE", f"span belongs to file {span.file_id}, not {self.file_id}", path=self.path)


def _validate_utf8(data: bytes, path: str) -> None:
    """Strict UTF-8 plus no NUL; on failure raise with the exact position of the first bad byte."""
    nul = data.find(b"\x00")
    try:
        data.decode("utf-8")
        bad = None
    except UnicodeDecodeError as exc:
        bad = exc
    if nul != -1 and (bad is None or nul < bad.start):
        _fail("SOURCE_NUL_BYTE", "source contains a NUL byte", data, nul, path)
    if bad is not None:
        _fail("SOURCE_INVALID_UTF8", f"invalid UTF-8 ({bad.reason})", data, bad.start, path)


def _fail(code: str, message: str, data: bytes, offset: int, path: str) -> None:
    bom = len(_BOM) if data.startswith(_BOM) else 0
    prefix = data[:offset]
    line = 1 + len(_NEWLINE.findall(prefix, bom))
    last = None
    for m in _NEWLINE.finditer(prefix, bom):
        last = m.end()
    start = last if last is not None else bom
    col = len(prefix[start:].decode("utf-8", errors="replace")) + 1
    raise SourceError(code, message, path=path, offset=offset, line=line, col=col)


class SourceManager:
    """Owns every loaded source; hands out stable ``file_id`` values (0, 1, 2, ...)."""

    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES):
        self.max_bytes = max_bytes
        self._files: list = []
        self._by_path: dict = {}
        self._lock = threading.RLock()

    # -- loading
    def load(self, path: "str | os.PathLike[str]") -> SourceFile:
        try:
            p = Path(path)
            real = str(p.resolve(strict=True))
        except (OSError, TypeError, ValueError) as exc:
            raise SourceError("SOURCE_NOT_FOUND", f"cannot open source file: {exc}", path=str(path)) from exc
        if not Path(real).is_file():
            raise SourceError("SOURCE_NOT_A_FILE", "not a regular file", path=str(path))
        try:
            size = os.path.getsize(real)
            if size > self.max_bytes:
                raise SourceError("SOURCE_TOO_LARGE", f"{size} bytes exceeds the {self.max_bytes} byte limit", path=str(path))
            data = Path(real).read_bytes()
        except PermissionError as exc:
            raise SourceError("SOURCE_UNREADABLE", f"permission denied: {exc}", path=str(path)) from exc
        except OSError as exc:
            raise SourceError("SOURCE_UNREADABLE", f"cannot read: {exc}", path=str(path)) from exc
        return self._register(str(path), real, data)

    def add_text(self, name: str, text: str) -> SourceFile:
        """Register in-memory source (REPL, tests, LSP buffers) under a display ``name``."""
        if not isinstance(text, str):
            raise SourceError("SOURCE_INVALID", f"source text must be str, got {type(text).__name__}", path=name)
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise SourceError("SOURCE_INVALID_UTF8", f"text is not valid Unicode ({exc.reason})", path=name,
                              offset=exc.start) from exc
        return self._register(name, None, data)

    def add_bytes(self, name: str, data: bytes) -> SourceFile:
        if not isinstance(data, (bytes, bytearray)):
            raise SourceError("SOURCE_INVALID", f"source must be bytes, got {type(data).__name__}", path=name)
        return self._register(name, None, bytes(data))

    def _register(self, display: str, real: Optional[str], data: bytes) -> SourceFile:
        if len(data) > self.max_bytes:
            raise SourceError("SOURCE_TOO_LARGE", f"{len(data)} bytes exceeds the {self.max_bytes} byte limit", path=display)
        _validate_utf8(data, display)
        with self._lock:
            if real is not None:
                prior = self._by_path.get(real)
                if prior is not None and self._files[prior].digest == hashlib.sha256(data).hexdigest():
                    return self._files[prior]
            sf = SourceFile(len(self._files), display, data)
            self._files.append(sf)
            if real is not None:
                self._by_path[real] = sf.file_id
            return sf

    # -- lookup
    def get(self, file_id: int) -> SourceFile:
        with self._lock:
            if isinstance(file_id, bool) or not isinstance(file_id, int) or not 0 <= file_id < len(self._files):
                raise SourceError("FILE_UNKNOWN", f"unknown file id {file_id!r}")
            return self._files[file_id]

    def __len__(self) -> int:
        return len(self._files)

    def locate(self, file_id: int, offset: int) -> Location:
        return self.get(file_id).locate(offset)

    def locate_span(self, span: Span) -> tuple:
        return self.get(span.file_id).locate_span(span)

    def text(self, span: Span) -> str:
        return self.get(span.file_id).slice(span)

    def format(self, span: Span) -> str:
        """``path:line:col`` of the span start, ``path:l1:c1-l2:c2`` when it covers more than one position."""
        a, b = self.locate_span(span)
        if span.empty:
            return str(a)
        return f"{a.path}:{a.line}:{a.col}-{b.line}:{b.col}" if a.line != b.line else f"{a.path}:{a.line}:{a.col}-{b.col}"


def main(argv: Optional[list] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:  # python source_mgr.py FILE OFFSET...   print locations
        mgr = SourceManager()
        sf = mgr.load(args[0])
        for off in args[1:] or ["0"]:
            print(sf.locate(int(off)))
        return 0
    with tempfile.TemporaryDirectory(prefix="whisp006_") as tmp:
        path = Path(tmp) / "demo.wh"
        src = "let greeting = \"héllo\"\r\nlet 名前 = \"日本語 🙂\"\nprint(名前)\rend"
        path.write_bytes(_BOM + src.encode("utf-8"))
        mgr = SourceManager()
        sf = mgr.load(path)
        again = mgr.load(path)
        assert again.file_id == sf.file_id and sf.line_count == 4 and sf.has_wh_extension
        data = sf.data
        off = data.index("日本語".encode())
        loc = sf.locate(off)
        print(f"'日本語' at byte {off} -> line {loc.line}, col {loc.col} (byte col {loc.byte_col})")
        assert (loc.line, loc.col, loc.byte_col) == (2, 11, 15)
        emoji_at = data.index("🙂".encode())
        before, after = sf.locate(emoji_at), sf.locate(emoji_at + len("🙂".encode()))
        print(f"emoji col {before.col} (utf16 {before.utf16_col}); next char col {after.col} (utf16 {after.utf16_col})")
        assert before.utf16_col == before.col and after.utf16_col == after.col + 1  # emoji = 2 UTF-16 units
        span = Span(sf.file_id, off, off + len("日本語 🙂".encode()))
        print(f"span text {mgr.text(span)!r} at {mgr.format(span)}")
        assert sf.offset_of(loc.line, loc.col) == off
        assert sf.line_text(3) == "print(名前)"
        try:
            mgr.add_bytes("bad.wh", b"let x = \xff\n")
            raise AssertionError("invalid UTF-8 accepted")
        except SourceError as exc:
            print(f"rejected: {exc}")
            assert (exc.code, exc.line, exc.col) == ("SOURCE_INVALID_UTF8", 1, 9)
    print(f"{PASS_TOKEN}: strict UTF-8 loading and exact byte-offset to line/col mapping")
    return 0


if __name__ == "__main__":
    sys.exit(main())
