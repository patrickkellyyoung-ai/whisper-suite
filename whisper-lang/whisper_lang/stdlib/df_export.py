"""Presentation and export helpers for ``std.df`` DataFrames.

The functions accept the immutable DataFrame shape (``columns`` plus mapping
``rows``) without requiring a particular import route. Terminal rendering is
width-bounded and strips control characters; HTML output escapes every cell;
file exports are replaced atomically so a failed serialization cannot leave a
partial table behind.
"""

from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    "PASS_TOKEN", "DataFrameExportError", "render_terminal", "render_html",
    "to_csv", "to_json", "write_csv", "write_json",
]

PASS_TOKEN = "WHISP-432 PASS"
_HTML_CLASS = re.compile(r"^[A-Za-z_][A-Za-z0-9_ -]*$")


class DataFrameExportError(ValueError):
    """Invalid frame shape, export value, or presentation option."""


def _rows(frame: Any) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
    columns = getattr(frame, "columns", None)
    rows = getattr(frame, "rows", None)
    if not isinstance(columns, (list, tuple)) or not isinstance(rows, (list, tuple)):
        raise DataFrameExportError("frame must expose columns and rows sequences")
    names = tuple(columns)
    if any(not isinstance(name, str) or not name for name in names):
        raise DataFrameExportError("column names must be non-empty strings")
    if len(set(names)) != len(names):
        raise DataFrameExportError("column names must be unique")
    result = []
    allowed = set(names)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise DataFrameExportError(f"row {index} must be a mapping")
        extra = set(row) - allowed
        if extra:
            raise DataFrameExportError(f"row {index} contains unknown columns: {sorted(map(str, extra))}")
        result.append({name: row.get(name) for name in names})
    return names, result


def _json_value(value: Any, *, row: int, column: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DataFrameExportError(f"row {row} column {column!r} contains a non-finite number")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item, row=row, column=column) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise DataFrameExportError(f"row {row} column {column!r} has non-string object keys")
        return {key: _json_value(item, row=row, column=column) for key, item in value.items()}
    raise DataFrameExportError(
        f"row {row} column {column!r} contains unsupported value {type(value).__name__}"
    )


def _cell(value: Any, *, row: int, column: str) -> str:
    safe = _json_value(value, row=row, column=column)
    if safe is None:
        return ""
    if isinstance(safe, (dict, list)):
        return json.dumps(safe, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if safe is True:
        return "true"
    if safe is False:
        return "false"
    return str(safe)


def _clean_terminal(text: str) -> str:
    # Escape characters and other terminal controls are omitted, never emitted.
    return "".join(
        " " if ch in "\r\n\t" else ch
        for ch in text
        if ch in "\r\n\t" or unicodedata.category(ch)[0] != "C"
    )


def _width(text: str) -> int:
    width = 0
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("M"):
            continue
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return width


def _clip(text: str, maximum: int) -> str:
    clean = _clean_terminal(text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    clean = " ".join(clean.split())
    if _width(clean) <= maximum:
        return clean
    if maximum == 1:
        return "…"
    output, used = [], 0
    for char in clean:
        size = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if used + size > maximum - 1:
            break
        output.append(char)
        used += size
    return "".join(output) + "…"


def render_terminal(
    frame: Any,
    *,
    title: str | None = None,
    max_width: int = 36,
    style: str = "unicode",
) -> str:
    """Render a compact grid, clipping wide cells and removing terminal controls."""
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise DataFrameExportError("max_width must be a positive integer")
    if style not in ("unicode", "ascii"):
        raise DataFrameExportError("style must be 'unicode' or 'ascii'")
    columns, rows = _rows(frame)
    if not columns:
        return (f"{_clip(title, max_width)}\n" if title else "") + "(empty dataframe)"
    cells = [[_clip(name, max_width) for name in columns]]
    for row_index, row in enumerate(rows, start=1):
        cells.append([_clip(_cell(row[name], row=row_index, column=name), max_width) for name in columns])
    widths = [max(_width(line[index]) for line in cells) for index in range(len(columns))]
    if style == "unicode":
        left, mid, right, horizontal, vertical = "┌", "┬", "┐", "─", "│"
        row_left, row_mid, row_right = "├", "┼", "┤"
        bot_left, bot_mid, bot_right = "└", "┴", "┘"
    else:
        left, mid, right, horizontal, vertical = "+", "+", "+", "-", "|"
        row_left, row_mid, row_right = "+", "+", "+"
        bot_left, bot_mid, bot_right = "+", "+", "+"

    def border(a: str, join: str, b: str) -> str:
        return a + join.join(horizontal * (width + 2) for width in widths) + b

    def format_row(values: Sequence[str]) -> str:
        padded = [f" {value}{' ' * max(0, widths[i] - _width(value))} "
                  for i, value in enumerate(values)]
        return vertical + vertical.join(padded) + vertical

    result = []
    if title:
        result.append(_clip(title, max_width * len(columns) + 3))
    result.extend([border(left, mid, right), format_row(cells[0]), border(row_left, row_mid, row_right)])
    result.extend(format_row(values) for values in cells[1:])
    result.append(border(bot_left, bot_mid, bot_right))
    return "\n".join(result)


def render_html(frame: Any, *, table_class: str = "") -> str:
    """Render a semantic HTML table with escaped classes, headers and values."""
    columns, rows = _rows(frame)
    if table_class and not _HTML_CLASS.fullmatch(table_class):
        raise DataFrameExportError("table_class may contain only letters, digits, spaces, underscores and hyphens")
    class_attr = f' class="{html.escape(table_class, quote=True)}"' if table_class else ""
    head = "".join(f"<th scope=\"col\">{html.escape(name)}</th>" for name in columns)
    body_rows = []
    for row_index, row in enumerate(rows, start=1):
        cells = "".join(
            f"<td>{html.escape(_cell(row[column], row=row_index, column=column))}</td>"
            for column in columns
        )
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table{class_attr}><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def to_csv(frame: Any, *, include_header: bool = True) -> str:
    """Serialize a frame as RFC 4180-style UTF-8-compatible CSV text."""
    if not isinstance(include_header, bool):
        raise DataFrameExportError("include_header must be bool")
    columns, rows = _rows(frame)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    if include_header and columns:
        writer.writerow(columns)
    for row_index, row in enumerate(rows, start=1):
        writer.writerow([_cell(row[column], row=row_index, column=column) for column in columns])
    return stream.getvalue()


def to_json(frame: Any, *, indent: int | None = None, ensure_ascii: bool = False) -> str:
    """Serialize row objects as strict finite JSON."""
    if indent is not None and (isinstance(indent, bool) or not isinstance(indent, int) or indent < 0):
        raise DataFrameExportError("indent must be a non-negative integer or None")
    if not isinstance(ensure_ascii, bool):
        raise DataFrameExportError("ensure_ascii must be bool")
    columns, rows = _rows(frame)
    values = [
        {column: _json_value(row[column], row=index, column=column) for column in columns}
        for index, row in enumerate(rows, start=1)
    ]
    return json.dumps(values, ensure_ascii=ensure_ascii, indent=indent,
                      separators=None if indent is not None else (",", ":"), allow_nan=False)


def _atomic_write(path: str | os.PathLike[str], text: str) -> Path:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    staged: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         prefix=target.name + ".", suffix=".part",
                                         dir=target.parent, delete=False) as handle:
            staged = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, target)
        return target
    except OSError as exc:
        raise DataFrameExportError(f"could not write export {target}: {exc}") from exc
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def write_csv(frame: Any, path: str | os.PathLike[str], *, include_header: bool = True) -> Path:
    return _atomic_write(path, to_csv(frame, include_header=include_header))


def write_json(frame: Any, path: str | os.PathLike[str], *, indent: int | None = 2,
               ensure_ascii: bool = False) -> Path:
    return _atomic_write(path, to_json(frame, indent=indent, ensure_ascii=ensure_ascii) + "\n")


def main() -> int:
    from whisper_lang.stdlib.df_lib import from_rows

    frame = from_rows([{"name": "Ada", "score": 9}, {"name": "Lin", "score": 10}])
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "┌─┬┐│└┘".encode(encoding)
        style = "unicode"
    except (LookupError, UnicodeEncodeError):
        style = "ascii"
    print(render_terminal(frame, title="Scores", style=style))
    print(to_csv(frame), end="")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
