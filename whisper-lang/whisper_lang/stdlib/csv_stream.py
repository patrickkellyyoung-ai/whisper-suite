"""Bounded UTF-8 CSV streams and atomic iterable-to-file writers."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import io
import math
import os
import re
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import TextIO

__all__ = ["CsvStreamError", "read_rows", "read_dicts", "write_rows", "write_dicts"]
_MAX_BYTES = 1_048_576


class CsvStreamError(ValueError):
    def __init__(self, code: str, message: str, *, line_number: int | None = None):
        self.code, self.line_number = code, line_number
        super().__init__(message)


def _settings(delimiter: str, max_line_bytes: int, max_record_bytes: int, max_columns: int) -> None:
    if (not isinstance(delimiter, str) or len(delimiter) != 1
            or delimiter in '\r\n\0"' or 0xD800 <= ord(delimiter) <= 0xDFFF):
        raise CsvStreamError("INVALID_INPUT", "delimiter must be one valid nonquote, nonnewline character")
    for name, value in (("max_line_bytes", max_line_bytes), ("max_record_bytes", max_record_bytes),
                        ("max_columns", max_columns)):
        if type(value) is not int or value < 1:
            raise CsvStreamError("INVALID_INPUT", f"{name} must be a positive integer")


class _BoundedLines:
    def __init__(self, handle: TextIO, max_line_bytes: int, max_record_bytes: int):
        self.handle = handle
        self.max_line_bytes, self.max_record_bytes = max_line_bytes, max_record_bytes
        self.line_number = self.record_bytes = 0

    def __iter__(self):
        return self

    def __next__(self) -> str:
        try:
            line = self.handle.readline(self.max_line_bytes + 1)
        except UnicodeDecodeError as error:
            offset = len(re.findall(rb"\r\n|\r|\n", error.object[:error.start]))
            raise CsvStreamError("INVALID_UTF8", "CSV must be UTF-8",
                                 line_number=self.line_number + offset + 1) from error
        if not line:
            raise StopIteration
        self.line_number += 1
        size = len(line.encode("utf-8"))
        if size > self.max_line_bytes:
            raise CsvStreamError("LINE_TOO_LARGE", "CSV physical line exceeds byte limit",
                                 line_number=self.line_number)
        self.record_bytes += size
        if self.record_bytes > self.max_record_bytes:
            raise CsvStreamError("RECORD_TOO_LARGE", "CSV logical record exceeds byte limit",
                                 line_number=self.line_number)
        return line


def _records(path: Path | str, delimiter: str, max_line_bytes: int,
             max_record_bytes: int, max_columns: int, skip_blank: bool) -> Iterator[tuple[list[str], int]]:
    _settings(delimiter, max_line_bytes, max_record_bytes, max_columns)
    if not isinstance(skip_blank, bool):
        raise CsvStreamError("INVALID_INPUT", "skip_blank must be bool")
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        lines = _BoundedLines(handle, max_line_bytes, max_record_bytes)
        reader = csv.reader(lines, delimiter=delimiter, strict=True)
        while True:
            lines.record_bytes = 0
            start_line = lines.line_number + 1
            try:
                row = next(reader)
            except StopIteration:
                return
            except csv.Error as error:
                raise CsvStreamError("PARSE_ERROR", str(error), line_number=lines.line_number) from error
            if len(row) > max_columns:
                raise CsvStreamError("TOO_MANY_COLUMNS", "CSV row exceeds column limit", line_number=start_line)
            if row or not skip_blank:
                yield row, start_line


def read_rows(path: Path | str, *, delimiter: str = ",", max_line_bytes: int = _MAX_BYTES,
              max_record_bytes: int = _MAX_BYTES, max_columns: int = 1024,
              skip_blank: bool = True) -> Iterator[list[str]]:
    """Yield string-valued rows without loading the file. Close when stopping early.

    Physical and multiline logical records have independent UTF-8 byte bounds.
    LF, CRLF and CR line endings are supported. The Python csv process-level
    field-size limit is respected, never modified; its errors are explicit.
    """
    with closing(_records(path, delimiter, max_line_bytes, max_record_bytes,
                          max_columns, skip_blank)) as records:
        for row, _ in records:
            yield row


def _header(fields: list[str], line_number: int) -> list[str]:
    if (not fields or not all(isinstance(field, str) and field.strip() for field in fields)
            or len(set(fields)) != len(fields)):
        raise CsvStreamError("INVALID_HEADER", "headers must be unique nonblank strings",
                             line_number=line_number)
    return fields


def read_dicts(path: Path | str, *, delimiter: str = ",", max_line_bytes: int = _MAX_BYTES,
               max_record_bytes: int = _MAX_BYTES, max_columns: int = 1024) -> Iterator[dict[str, str]]:
    """Use the first nonblank row as headers; missing/extra cells never silently fill."""
    with closing(_records(path, delimiter, max_line_bytes, max_record_bytes,
                          max_columns, True)) as records:
        try:
            fields, line_number = next(records)
        except StopIteration as error:
            raise CsvStreamError("INVALID_HEADER", "CSV file has no header", line_number=1) from error
        _header(fields, line_number)
        for row, start_line in records:
            if len(row) != len(fields):
                raise CsvStreamError("WIDTH_MISMATCH", "row width differs from header", line_number=start_line)
            yield dict(zip(fields, row))


def _field(value: object, line_number: int) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and (not isinstance(value, float) or math.isfinite(value)):
        return str(value)
    raise CsvStreamError("INVALID_FIELD", "fields must be strings or finite scalar numbers/bools",
                         line_number=line_number)


def _encode(row: Iterable[object], delimiter: str, max_line_bytes: int,
            max_record_bytes: int, max_columns: int, line_number: int) -> tuple[bytes, int]:
    if isinstance(row, (str, bytes, Mapping)):
        raise CsvStreamError("INVALID_ROW", "row must be an iterable of fields", line_number=line_number)
    fields = []
    minimum = 2
    for value in row:
        if len(fields) >= max_columns:
            raise CsvStreamError("TOO_MANY_COLUMNS", "CSV row exceeds column limit", line_number=line_number)
        field = _field(value, line_number)
        if len(field) > max_record_bytes:
            raise CsvStreamError("RECORD_TOO_LARGE", "CSV field exceeds record limit", line_number=line_number)
        try:
            minimum += len(field.encode("utf-8")) + (len(delimiter.encode("utf-8")) if fields else 0)
        except UnicodeEncodeError as error:
            raise CsvStreamError("INVALID_UTF8", "CSV fields must be UTF-8", line_number=line_number) from error
        if minimum > max_record_bytes:
            raise CsvStreamError("RECORD_TOO_LARGE", "CSV row exceeds record limit", line_number=line_number)
        fields.append(field)
    if not fields:
        raise CsvStreamError("INVALID_ROW", "empty rows are ambiguous blank lines", line_number=line_number)
    with io.StringIO(newline="") as buffer:
        csv.writer(buffer, delimiter=delimiter, lineterminator="\r\n").writerow(fields)
        text = buffer.getvalue()
    raw = text.encode("utf-8")
    if len(raw) > max_record_bytes:
        raise CsvStreamError("RECORD_TOO_LARGE", "quoted CSV row exceeds record limit", line_number=line_number)
    physical_lines = 0
    with io.StringIO(text, newline="") as lines:
        for line in lines:
            if len(line.encode("utf-8")) > max_line_bytes:
                raise CsvStreamError("LINE_TOO_LARGE", "CSV physical line exceeds byte limit",
                                     line_number=line_number + physical_lines)
            physical_lines += 1
    return raw, physical_lines


def write_rows(path: Path | str, rows: Iterable[Iterable[object]], *, delimiter: str = ",",
               max_line_bytes: int = _MAX_BYTES, max_record_bytes: int = _MAX_BYTES,
               max_columns: int = 1024) -> int:
    """Consume rows once into same-directory staging, then fsync and atomic replace.

    Encoding/producer failure preserves the existing target and removes staging.
    Numeric/bool fields become strings; None/objects/nonfinite floats are errors.
    Memory depends on bounded individual records, not total file size.
    """
    _settings(delimiter, max_line_bytes, max_record_bytes, max_columns)
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=target.name + ".", suffix=".part",
                                     dir=target.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        count, line_number = 0, 1
        with staging.open("wb") as handle:
            for count, row in enumerate(rows, 1):
                raw, physical_lines = _encode(row, delimiter, max_line_bytes, max_record_bytes,
                                               max_columns, line_number)
                handle.write(raw)
                line_number += physical_lines
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, target)
        return count
    finally:
        if staging.exists():
            staging.unlink()


def write_dicts(path: Path | str, rows: Iterable[Mapping[str, object]], fieldnames: Iterable[str],
                *, delimiter: str = ",", max_line_bytes: int = _MAX_BYTES,
                max_record_bytes: int = _MAX_BYTES, max_columns: int = 1024) -> int:
    _settings(delimiter, max_line_bytes, max_record_bytes, max_columns)
    if isinstance(fieldnames, (str, bytes)):
        raise CsvStreamError("INVALID_HEADER", "fieldnames must be an iterable of header names")
    fields = list(islice(fieldnames, max_columns + 1))
    if len(fields) > max_columns:
        raise CsvStreamError("TOO_MANY_COLUMNS", "headers exceed column limit")
    _header(fields, 1)

    def records():
        yield fields
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != set(fields):
                raise CsvStreamError("WIDTH_MISMATCH", "dict keys must exactly match headers")
            yield [row[field] for field in fields]

    return write_rows(path, records(), delimiter=delimiter, max_line_bytes=max_line_bytes,
                      max_record_bytes=max_record_bytes, max_columns=max_columns) - 1


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_455_csv_stream.py"), "-q", "-s"])
    if result == 0:
        print("WHISP_455_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
