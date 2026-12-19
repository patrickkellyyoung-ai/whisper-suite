"""WHISP-430: dependency-free DataFrame support for local tabular data.

Rows are dictionaries keyed by the declared column names. ``DataFrame`` is
immutable by convention: constructors copy their input rows and transformations
return new frames. CSV values remain strings (CSV has no intrinsic type system);
JSON values retain their native Python types.
"""
from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["DataFrame", "DataFrameError", "from_rows", "read_csv", "read_json"]


class DataFrameError(ValueError):
    """Invalid tabular data or an unknown requested column."""


@dataclass(frozen=True)
class DataFrame:
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]

    def __init__(self, columns: Sequence[str], rows: Iterable[Mapping[str, Any]] = ()):
        names = tuple(str(c) for c in columns)
        if any(not name for name in names):
            raise DataFrameError("column names must be nonempty")
        if len(set(names)) != len(names):
            raise DataFrameError("column names must be unique")
        copied = []
        allowed = set(names)
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise DataFrameError(f"row {index} must be a mapping")
            extra = set(row) - allowed
            if extra:
                raise DataFrameError(f"row {index} contains unknown columns: {sorted(map(str, extra))}")
            copied.append({name: row.get(name) for name in names})
        object.__setattr__(self, "columns", names)
        object.__setattr__(self, "rows", tuple(copied))

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.columns))

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def filter(self, predicate: Callable[[Mapping[str, Any]], bool] | None = None,
               **equals: Any) -> "DataFrame":
        """Return rows matching a predicate and/or column equality conditions."""
        self._require_columns(equals)
        if predicate is not None and not callable(predicate):
            raise DataFrameError("predicate must be callable")
        selected = []
        for row in self.rows:
            if all(row[name] == expected for name, expected in equals.items()) and (
                predicate is None or bool(predicate(dict(row)))
            ):
                selected.append(row)
        return DataFrame(self.columns, selected)

    def select(self, *columns: str) -> "DataFrame":
        """Project columns in the requested order; preserves row order and count."""
        if len(columns) == 1 and isinstance(columns[0], (list, tuple)):
            columns = tuple(columns[0])
        if not columns:
            raise DataFrameError("select requires at least one column")
        if len(set(columns)) != len(columns):
            raise DataFrameError("select columns must be unique")
        self._require_columns(columns)
        return DataFrame(columns, ({name: row[name] for name in columns} for row in self.rows))

    def to_dicts(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.rows]

    def to_json(self, *, indent: int | None = None, ensure_ascii: bool = False) -> str:
        return json.dumps(self.to_dicts(), ensure_ascii=ensure_ascii, indent=indent,
                          separators=None if indent is not None else (",", ":"), allow_nan=False)

    def to_csv(self, *, include_header: bool = True) -> str:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=self.columns, extrasaction="raise", lineterminator="\n")
        if include_header:
            writer.writeheader()
        writer.writerows(self.rows)
        return stream.getvalue()

    def _require_columns(self, names: Iterable[str]) -> None:
        missing = [name for name in names if name not in self.columns]
        if missing:
            raise DataFrameError(f"unknown column(s): {', '.join(map(str, missing))}")


def from_rows(rows: Iterable[Mapping[str, Any]], columns: Sequence[str] | None = None) -> DataFrame:
    materialized = list(rows)
    if columns is None:
        if not materialized:
            raise DataFrameError("columns are required for an empty row collection")
        first = materialized[0]
        if not isinstance(first, Mapping):
            raise DataFrameError("rows must be mappings")
        columns = list(first.keys())
    return DataFrame(columns, materialized)


def read_csv(source: str | Path, *, delimiter: str = ",", encoding: str = "utf-8-sig") -> DataFrame:
    """Read a path or CSV text. Header names are preserved and values are strings."""
    text = _read_text_or_literal(source, encoding)
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        if reader.fieldnames is None:
            raise DataFrameError("CSV input is missing a header row")
        headers = [h.strip() if h is not None else "" for h in reader.fieldnames]
        if any(not h for h in headers):
            raise DataFrameError("CSV headers must be nonempty")
        if len(set(headers)) != len(headers):
            raise DataFrameError("CSV headers must be unique")
        rows = []
        for line, row in enumerate(reader, start=2):
            if None in row:
                raise DataFrameError(f"CSV row {line} has more fields than the header")
            if any(value is None for value in row.values()):
                raise DataFrameError(f"CSV row {line} has fewer fields than the header")
            rows.append({headers[i]: row[original] for i, original in enumerate(reader.fieldnames)})
        return DataFrame(headers, rows)
    except csv.Error as exc:
        raise DataFrameError(f"invalid CSV: {exc}") from exc


def read_json(source: str | Path, *, encoding: str = "utf-8") -> DataFrame:
    """Read a JSON array of objects (or an object with a ``data`` array)."""
    text = _read_text_or_literal(source, encoding)
    try:
        value = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise DataFrameError(f"invalid JSON: {exc}") from exc
    if isinstance(value, dict) and isinstance(value.get("data"), list):
        value = value["data"]
    if not isinstance(value, list):
        raise DataFrameError("JSON table input must be an array of objects or an object containing a data array")
    if not value:
        return DataFrame((), ())
    if any(not isinstance(row, dict) for row in value):
        raise DataFrameError("every JSON table row must be an object")
    columns = list(value[0].keys())
    if any(set(row) != set(columns) for row in value):
        raise DataFrameError("JSON table rows must have the same keys")
    return DataFrame(columns, value)


def _reject_json_constant(value: str):
    raise ValueError(f"non-standard JSON constant {value} is not allowed")


def _read_text_or_literal(source: str | Path, encoding: str) -> str:
    if isinstance(source, Path):
        return source.read_text(encoding=encoding)
    if not isinstance(source, str):
        raise DataFrameError("source must be a path or string")
    # Existing string paths are files; other strings are treated as in-memory content.
    path = Path(source)
    try:
        if "\n" not in source and "\r" not in source and path.is_file():
            return path.read_text(encoding=encoding)
    except OSError:
        pass
    return source
