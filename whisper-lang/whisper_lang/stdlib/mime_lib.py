"""Bounded file identification: magic precedes extension hints and UTF-8 sniffing.

A matching signature identifies a format, not a fully validated or safe file.
Unknown binary contents never become text merely because decoding happens to work.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import codecs
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@dataclass(frozen=True)
class FileType:
    mime: str
    extension: str | None
    source: str
    encoding: str | None = None


_EXTENSIONS = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".pdf": "application/pdf",
    ".zip": "application/zip", ".gguf": "application/x-gguf",
    ".sqlite": "application/vnd.sqlite3", ".sqlite3": "application/vnd.sqlite3",
    ".json": "application/json", ".txt": "text/plain", ".wh": "text/x-whisper",
    ".md": "text/markdown", ".html": "text/html", ".htm": "text/html",
    ".csv": "text/csv", ".xml": "application/xml", ".yaml": "application/yaml",
    ".yml": "application/yaml", ".gz": "application/gzip", ".tar": "application/x-tar",
    ".wasm": "application/wasm", ".exe": "application/vnd.microsoft.portable-executable",
}

_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png", ".png"),
    (b"%PDF-", "application/pdf", ".pdf"),
    (b"PK\x03\x04", "application/zip", ".zip"),
    (b"PK\x05\x06", "application/zip", ".zip"),
    (b"PK\x07\x08", "application/zip", ".zip"),
    (b"GGUF", "application/x-gguf", ".gguf"),
    (b"SQLite format 3\0", "application/vnd.sqlite3", ".sqlite"),
    (b"\xff\xd8\xff", "image/jpeg", ".jpg"),
    (b"GIF87a", "image/gif", ".gif"),
    (b"GIF89a", "image/gif", ".gif"),
    (b"\x1f\x8b", "application/gzip", ".gz"),
    (b"\0asm", "application/wasm", ".wasm"),
)


def guess_extension(filename: str | Path) -> FileType | None:
    extension = Path(filename).suffix.lower()
    mime = _EXTENSIONS.get(extension)
    return FileType(mime, extension, "extension") if mime else None


def _utf8(data: bytes, *, complete: bool) -> str | None:
    try:
        text = codecs.getincrementaldecoder("utf-8-sig")(errors="strict").decode(data, final=complete)
    except UnicodeDecodeError:
        return None
    if not text and data not in (b"", codecs.BOM_UTF8):
        return None
    if any((ord(char) < 32 and char not in "\t\r\n\f") or 0x7F <= ord(char) <= 0x9F for char in text):
        return None
    return text


def _detect(data: bytes, filename: str | Path | None, *, complete: bool) -> FileType:
    for signature, mime, extension in _SIGNATURES:
        if data.startswith(signature):
            return FileType(mime, extension, "magic")
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return FileType("image/webp", ".webp", "magic")
    text = _utf8(data, complete=complete)
    hint = guess_extension(filename) if filename is not None else None
    if hint is not None:
        return FileType(hint.mime, hint.extension, hint.source, "utf-8" if text is not None else None)
    if not data:
        return FileType("application/x-empty", None, "empty")
    if text is not None:
        return FileType("text/plain", ".txt", "utf8", "utf-8")
    return FileType("application/octet-stream", None, "unknown")


def detect_bytes(data: bytes, filename: str | Path | None = None) -> FileType:
    """Inspect a complete byte buffer; extension-only results are explicitly labeled."""
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    return _detect(data, filename, complete=True)


def detect_file(path: str | Path, *, sample_size: int = 8192) -> FileType:
    """Read at most sample_size+1 bytes, tolerating a partial UTF-8 sample boundary.

    Only the prefix is inspected, so later content can still be binary/invalid.
    """
    if type(sample_size) is not int or not 16 <= sample_size <= 1024 * 1024:
        raise ValueError("sample_size must be an integer from 16 through 1048576")
    filename = Path(path)
    with filename.open("rb") as stream:
        data = stream.read(sample_size + 1)
    return _detect(data[:sample_size], filename, complete=len(data) <= sample_size)


EXPORTS = {"FileType": FileType, "detect_bytes": detect_bytes,
           "detect_file": detect_file, "guess_extension": guess_extension}


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_331_mime.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-331 PASS: actual PNG/PDF/ZIP/GGUF/SQLite signatures, UTF-8 and bounded file reads")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
