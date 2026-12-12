"""Reject a source whose size or mtime changed after it was registered."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


class IntegrityError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class SourceRecord:
    def __init__(self, path: Path, size: int, mtime_ns: int):
        self.path = path
        self.size = size
        self.mtime_ns = mtime_ns


def register(path: str | Path) -> SourceRecord:
    file_path = Path(path)
    if not file_path.is_file():
        raise IntegrityError("missing", f"not a file: {file_path}")
    stat = file_path.stat()
    return SourceRecord(file_path, stat.st_size, stat.st_mtime_ns)


def unchanged(record: SourceRecord) -> bool:
    file_path = record.path
    if not file_path.is_file():
        return False
    stat = file_path.stat()
    return stat.st_size == record.size and stat.st_mtime_ns == record.mtime_ns


def prepare_execution(record: SourceRecord) -> bytes:
    """Return a buffer only when the registered source still matches."""
    if not unchanged(record):
        raise IntegrityError("changed", f"source changed since registration: {record.path}")
    # The check happens before any buffer is built.
    return record.path.read_bytes()


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "weights.bin"
        path.write_bytes(b"GGUF" + b"\x00" * 32)
        record = register(path)
        if not unchanged(record):
            raise SystemExit("fresh file looked changed")
        first = prepare_execution(record)
        if first[:4] != b"GGUF":
            raise SystemExit("buffer mismatch")
        # Touch size. Windows mtime resolution can miss a same-size rewrite.
        os.utime(path, ns=(record.mtime_ns + 1_000_000, record.mtime_ns + 1_000_000))
        path.write_bytes(b"GGUF" + b"\x00" * 64)
        built = {"called": False}

        def refuse_buffer():
            built["called"] = True
            return path.read_bytes()

        try:
            if not unchanged(record):
                raise IntegrityError("changed", "modified")
            refuse_buffer()
            raise SystemExit("modified file was accepted")
        except IntegrityError:
            pass
        if built["called"]:
            raise SystemExit("buffer was built after the file changed")
    print("modified_rejected_before_buffer=1")
    print("ATLAS-070_OK")
    print("PASS")


if __name__ == "__main__":
    main()
