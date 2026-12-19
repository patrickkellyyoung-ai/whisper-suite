"""Bounded UTF-8 JSON Lines streams, atomic overwrite and explicit single-writer append."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path

__all__ = ["JsonlError", "iter_records", "write_records", "read", "write"]


class JsonlError(ValueError):
    def __init__(self, code: str, message: str, *, line_number: int | None = None):
        self.code, self.line_number = code, line_number
        super().__init__(message)


def _limit(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise JsonlError("INVALID_INPUT", "max_line_bytes must be a positive integer")


def iter_records(path: Path | str, *, max_line_bytes: int = 1_048_576,
                 skip_blank: bool = True) -> Iterator[object]:
    """Yield one decoded JSON value per line; the byte bound includes its newline.

    Invalid records raise with their physical line number; they are never
    silently skipped. Close the returned generator when stopping early.
    """
    _limit(max_line_bytes)
    if not isinstance(skip_blank, bool):
        raise JsonlError("INVALID_INPUT", "skip_blank must be bool")
    with Path(path).open("rb") as handle:
        line_number = 0
        while True:
            raw = handle.readline(max_line_bytes + 1)
            if not raw:
                return
            line_number += 1
            if len(raw) > max_line_bytes:
                raise JsonlError("LINE_TOO_LARGE", "JSONL line exceeds max_line_bytes", line_number=line_number)
            if skip_blank and not raw.strip():
                continue

            def invalid_constant(value):
                raise JsonlError("INVALID_JSON", f"nonfinite JSON constant {value}", line_number=line_number)

            try:
                record = json.loads(raw.decode("utf-8"), parse_constant=invalid_constant)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise JsonlError("INVALID_JSON", "invalid UTF-8 JSONL record",
                                 line_number=line_number) from error
            yield record


def _encode(record: object, line_number: int, max_line_bytes: int) -> bytes:
    try:
        raw = (json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    except (TypeError, ValueError) as error:
        raise JsonlError("INVALID_VALUE", "records must be finite JSON data", line_number=line_number) from error
    if len(raw) > max_line_bytes:
        raise JsonlError("LINE_TOO_LARGE", "encoded JSONL line exceeds max_line_bytes", line_number=line_number)
    return raw


def _stream(handle, records: Iterable[object], max_line_bytes: int, *, separator: bool = False) -> int:
    count = 0
    for count, record in enumerate(records, 1):
        raw = _encode(record, count, max_line_bytes)
        if separator:
            handle.write(b"\n")
            separator = False
        handle.write(raw)
    handle.flush()
    os.fsync(handle.fileno())
    return count


def write_records(path: Path | str, records: Iterable[object], *, append: bool = False,
                  max_line_bytes: int = 1_048_576) -> int:
    """Stream records once. Overwrite publishes only after the whole stream succeeds.

    Append requires one cooperating writer and may retain earlier complete
    records if a later record fails. It is not a batch transaction or a promise
    of cross-process append atomicity. Native I/O failures propagate explicitly.
    """
    _limit(max_line_bytes)
    if not isinstance(append, bool):
        raise JsonlError("INVALID_INPUT", "append must be bool")
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if append:
        with target.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            separator = False
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                separator = handle.read(1) != b"\n"
            return _stream(handle, records, max_line_bytes, separator=separator)
    with tempfile.NamedTemporaryFile(prefix=target.name + ".", suffix=".part",
                                     dir=target.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with staging.open("wb") as handle:
            count = _stream(handle, records, max_line_bytes)
        os.replace(staging, target)
        return count
    finally:
        if staging.exists():
            staging.unlink()


def read(path: Path | str, *, max_line_bytes: int = 1_048_576) -> Iterator[object]:
    return iter_records(path, max_line_bytes=max_line_bytes)


def write(path: Path | str, records: Iterable[object], *, append: bool = False,
          max_line_bytes: int = 1_048_576) -> int:
    return write_records(path, records, append=append, max_line_bytes=max_line_bytes)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_456_jsonl.py"), "-q"])
    if result == 0:
        print("WHISP_456_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
