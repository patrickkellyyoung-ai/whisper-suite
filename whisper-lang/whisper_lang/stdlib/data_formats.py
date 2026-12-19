"""Whisper stdlib: CSV & TOML parser/writer (WHISP-097).

Parse and emit CSV (RFC 4180) and TOML (1.0) documents.  Every function takes and returns **Whisper runtime values**
(``whisper_lang.vm.values``: ``Str``/``Int``/``Float``/``Bool``/``List``/``Map``/``Struct``) and reports failure as a
``Result`` instead of raising: ``Result(True, value)`` or ``Result(False, Map{code, message, line, column})``.

CSV
    ``csv_parse(text, ...)`` -> ``List`` of ``Map`` rows keyed by the header (or ``List`` of ``List`` of ``Str`` with
    ``header=False``).  Quoted fields may contain delimiters, doubled quotes and line breaks; ``\\n``, ``\\r\\n`` and
    ``\\r`` all end a record; a UTF-8 BOM is dropped; completely blank lines are skipped.  Strict: a stray quote, an
    unterminated quote, duplicate headers and ragged rows are errors with line/column.  ``infer=True`` turns
    ``123``/``1.5``/``true`` cells into ``Int``/``Float``/``Bool``.
    ``csv_emit(rows, ...)`` is the inverse; fields are quoted only when required.
TOML
    ``toml_parse(text)`` -> ``Map`` (parsing is done by the standard-library ``tomllib``, a conforming TOML 1.0 parser).
    TOML date/time values become ``Struct("TomlDateTime", kind, text)`` so they survive a round trip *as dates*, not
    strings.  ``toml_emit(map)`` is an original writer: scalars first, then ``[tables]`` and ``[[arrays of tables]]``,
    keys quoted only when needed, 64-bit integer range enforced, ``nan``/``inf`` supported.
Both formats round-trip: ``parse(emit(v)) == v`` for every representable ``v`` (property-tested).
"""
from __future__ import annotations

import io
import math
import re
import tomllib
from pathlib import Path
from typing import Any, Optional, Sequence

from whisper_lang.vm.values import Bool, Float, Int, List, Map, Result, Str, Struct, wmap

__all__ = ["csv_parse", "csv_emit", "toml_parse", "toml_emit", "csv_read_file", "csv_write_file", "toml_read_file",
           "toml_write_file", "toml_datetime", "to_value", "from_value", "ok", "err", "TOML_DATETIME"]

TOML_DATETIME = "TomlDateTime"
_INT_MIN, _INT_MAX = -(2 ** 63), 2 ** 63 - 1


# ====================================================================== Result helpers
def ok(value: Any) -> Result:
    return Result(True, value)


def err(code: str, message: str, line: int = 0, column: int = 0) -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message)),
                               (Str("line"), Int(line)), (Str("column"), Int(column))]))


class _Fail(Exception):
    def __init__(self, code: str, message: str, line: int = 0, column: int = 0) -> None:
        super().__init__(message)
        self.code, self.message, self.line, self.column = code, message, line, column

    def result(self) -> Result:
        return err(self.code, self.message, self.line, self.column)


# ====================================================================== python <-> whisper values
def toml_datetime(kind: str, text: str) -> Struct:
    return Struct(TOML_DATETIME, (("kind", Str(kind)), ("text", Str(text))))


def to_value(obj: Any) -> Any:
    """Plain Python data (dict/list/str/int/float/bool/datetime) -> Whisper value."""
    import datetime as dt
    if isinstance(obj, bool):
        return Bool(obj)
    if isinstance(obj, int):
        return Int(obj)
    if isinstance(obj, float):
        return Float(obj)
    if isinstance(obj, str):
        return Str(obj)
    if isinstance(obj, dict):
        return wmap([(Str(str(k)), to_value(v)) for k, v in obj.items()])
    if isinstance(obj, (list, tuple)):
        return List(tuple(to_value(v) for v in obj))
    if isinstance(obj, dt.datetime):
        text = obj.isoformat()
        if obj.tzinfo is not None:
            return toml_datetime("offset-date-time", text[:-6] + "Z" if text.endswith("+00:00") else text)
        return toml_datetime("local-date-time", text)
    if isinstance(obj, dt.date):
        return toml_datetime("local-date", obj.isoformat())
    if isinstance(obj, dt.time):
        return toml_datetime("local-time", obj.isoformat())
    raise _Fail("unsupported_value", f"cannot convert {type(obj).__name__} to a Whisper value")


def from_value(value: Any) -> Any:
    """Whisper value -> plain Python data (TomlDateTime becomes its text)."""
    if isinstance(value, (Int, Float, Bool)):
        return value.n
    if isinstance(value, Str):
        return value.text
    if isinstance(value, List):
        return [from_value(v) for v in value.items]
    if isinstance(value, Map):
        return {from_value(k): from_value(v) for k, v in value.items}
    if isinstance(value, Struct) and value.name == TOML_DATETIME:
        return dict(value.fields)["text"].text
    raise _Fail("unsupported_value", f"cannot convert {type(value).__name__} to plain data")


# ====================================================================== CSV
class _CsvError(Exception):
    def __init__(self, code: str, message: str, line: int, column: int) -> None:
        super().__init__(message)
        self.fail = _Fail(code, message, line, column)


def _check_delimiter(delimiter: Any) -> None:
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in '"\r\n':
        raise _Fail("csv_bad_delimiter", f"delimiter must be one character other than quote/CR/LF, got {delimiter!r}")


def _csv_records(text: str, delim: str) -> list:
    """RFC 4180 tokenizer -> list of (start_line, [fields]); blank lines skipped."""
    if text.startswith("﻿"):
        text = text[1:]
    records: list = []
    fields: list = []
    buf: list = []
    i, n = 0, len(text)
    line, col = 1, 1
    rec_line = 1
    quoted = False          # the current field was opened with a quote
    in_q = False
    q_line = q_col = 0
    after_q = False         # just closed a quoted section: only delimiter / EOL / EOF may follow
    pending = False         # something has been seen in this record (so an empty last field still counts)

    def end_field() -> None:
        nonlocal buf, quoted, after_q
        fields.append("".join(buf))
        buf, quoted, after_q = [], False, False

    def end_record() -> None:
        nonlocal fields, pending, rec_line
        end_field()
        if not (len(fields) == 1 and fields[0] == "" and not quoted_empty[0]):
            records.append((rec_line, fields))
        fields, pending = [], False
        quoted_empty[0] = False

    quoted_empty = [False]
    while i < n:
        ch = text[i]
        if in_q:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    buf.append('"'); i += 2; col += 2
                    continue
                in_q, after_q = False, True
                i += 1; col += 1
                continue
            buf.append(ch)
            if ch == "\n":
                line += 1; col = 1
            elif ch == "\r":
                if i + 1 < n and text[i + 1] == "\n":
                    buf.append("\n"); i += 1
                line += 1; col = 1
            else:
                col += 1
            i += 1
            continue
        if ch == delim:
            pending = True
            end_field(); i += 1; col += 1
            continue
        if ch in "\r\n":
            if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                i += 1
            if quoted or buf or fields or pending:
                if quoted and not buf and not fields:
                    quoted_empty[0] = True
                end_record()
            i += 1; line += 1; col = 1; rec_line = line
            continue
        pending = True
        if ch == '"':
            if buf or quoted or after_q:
                raise _CsvError("csv_unexpected_quote", "a quote may only open a field or be doubled inside a quoted field",
                                line, col)
            in_q, quoted = True, True
            q_line, q_col = line, col
            i += 1; col += 1
            continue
        if after_q:
            raise _CsvError("csv_text_after_quote", f"unexpected {ch!r} after the closing quote of a field", line, col)
        buf.append(ch)
        i += 1; col += 1
    if in_q:
        raise _CsvError("csv_unterminated_quote", "quoted field is never closed", q_line, q_col)
    if quoted or buf or fields or pending:
        if quoted and not buf and not fields:
            quoted_empty[0] = True
        end_record()
    return records


_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


def _infer(cell: str) -> Any:
    if _INT_RE.match(cell):
        return Int(int(cell))
    if _FLOAT_RE.match(cell):
        return Float(float(cell))
    if cell in ("true", "false"):
        return Bool(cell == "true")
    return Str(cell)


def csv_parse(text: Any, *, delimiter: str = ",", header: bool = True, infer: bool = False, ragged: str = "error") -> Result:
    """Parse CSV text. See the module docstring for the exact dialect."""
    try:
        if not isinstance(text, str):
            raise _Fail("csv_bad_type", f"csv text must be str, got {type(text).__name__}")
        _check_delimiter(delimiter)
        if ragged not in ("error", "pad"):
            raise _Fail("csv_bad_option", "ragged must be 'error' or 'pad'")
        try:
            records = _csv_records(text, delimiter)
        except _CsvError as exc:
            raise exc.fail
        conv = _infer if infer else Str
        if not header:
            width = None
            rows = []
            for ln, fields in records:
                if width is None:
                    width = len(fields)
                if len(fields) != width and ragged == "error":
                    raise _Fail("csv_ragged_row", f"row has {len(fields)} fields, expected {width}", ln, 1)
                if len(fields) < (width or 0):
                    fields = fields + [""] * (width - len(fields))
                elif width is not None and len(fields) > width:
                    raise _Fail("csv_ragged_row", f"row has {len(fields)} fields, expected {width}", ln, 1)
                rows.append(List(tuple(conv(f) for f in fields)))
            return ok(List(tuple(rows)))
        if not records:
            return ok(List(()))
        head_line, head = records[0]
        seen: dict = {}
        for idx, name in enumerate(head):
            if name in seen:
                raise _Fail("csv_duplicate_header", f"duplicate column name {name!r} (columns {seen[name] + 1} and {idx + 1})",
                            head_line, 1)
            seen[name] = idx
        out = []
        for ln, fields in records[1:]:
            if len(fields) > len(head) or (len(fields) < len(head) and ragged == "error"):
                raise _Fail("csv_ragged_row", f"row has {len(fields)} fields, header has {len(head)}", ln, 1)
            fields = fields + [""] * (len(head) - len(fields))
            out.append(wmap([(Str(h), conv(f)) for h, f in zip(head, fields)]))
        return ok(List(tuple(out)))
    except _Fail as exc:
        return exc.result()


def _cell(value: Any, delim: str, single_column: bool) -> str:
    if isinstance(value, Str):
        s = value.text
    elif isinstance(value, Bool):
        s = "true" if value.n else "false"
    elif isinstance(value, Int):
        s = str(value.n)
    elif isinstance(value, Float):
        if not math.isfinite(value.n):
            raise _Fail("csv_bad_value", f"non-finite float {value.n!r} cannot be written to CSV")
        s = repr(value.n)
    else:
        raise _Fail("csv_bad_value", f"cannot write a {type(value).__name__} into a CSV cell")
    if s == "" and single_column:
        return '""'
    if any(c in s for c in (delim, '"', "\r", "\n")):
        return '"' + s.replace('"', '""') + '"'
    return s


def csv_emit(rows: Any, *, delimiter: str = ",", columns: Optional[Sequence[str]] = None, newline: str = "\r\n") -> Result:
    """Emit a ``List`` of ``Map`` rows (header line included) or of ``List`` rows (no header)."""
    try:
        _check_delimiter(delimiter)
        if newline not in ("\r\n", "\n"):
            raise _Fail("csv_bad_option", "newline must be '\\r\\n' or '\\n'")
        if not isinstance(rows, List):
            raise _Fail("csv_bad_type", f"rows must be a List, got {type(rows).__name__}")
        items = rows.items
        if not items:
            return ok(Str(""))
        maps = [isinstance(r, Map) for r in items]
        if all(maps):
            keys: list = []
            for r in items:
                for k, _ in r.items:
                    if not isinstance(k, Str):
                        raise _Fail("csv_bad_value", "row keys must be Str")
                    if k.text not in keys:
                        keys.append(k.text)
            cols = list(columns) if columns is not None else sorted(keys)
            if columns is not None and not set(keys) <= set(cols):
                raise _Fail("csv_bad_option", f"rows have keys not in columns: {sorted(set(keys) - set(cols))}")
            if len(set(cols)) != len(cols):
                raise _Fail("csv_bad_option", "columns must be unique")
            lines = [delimiter.join(_cell(Str(c), delimiter, len(cols) == 1) for c in cols)]
            for r in items:
                d = {k.text: v for k, v in r.items}
                lines.append(delimiter.join(_cell(d.get(c, Str("")), delimiter, len(cols) == 1) for c in cols))
        elif not any(maps) and all(isinstance(r, List) for r in items):
            width = len(items[0].items)
            lines = []
            for r in items:
                if len(r.items) != width:
                    raise _Fail("csv_ragged_row", f"row has {len(r.items)} cells, expected {width}")
                lines.append(delimiter.join(_cell(c, delimiter, width == 1) for c in r.items))
        else:
            raise _Fail("csv_bad_type", "rows must be all Map or all List")
        return ok(Str(newline.join(lines) + newline))
    except _Fail as exc:
        return exc.result()


# ====================================================================== TOML
_POS_RE = re.compile(r"\(at line (\d+), column (\d+)\)")
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def toml_parse(text: Any) -> Result:
    """Parse a TOML 1.0 document into a ``Map``."""
    if not isinstance(text, str):
        return err("toml_bad_type", f"toml text must be str, got {type(text).__name__}")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        msg = str(exc)
        m = _POS_RE.search(msg)
        line, col = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        low = msg.lower()
        # tomllib words redefinitions as "Cannot overwrite a value" (keys) and "Cannot declare (...) twice" (tables)
        code = "toml_duplicate" if ("overwrite" in low or "twice" in low or "duplicate" in low) else "toml_syntax"
        return err(code, _POS_RE.sub("", msg).strip(), line, col)
    try:
        return ok(to_value(data))
    except _Fail as exc:
        return exc.result()


def _is_datetime(v: Any) -> bool:
    return isinstance(v, Struct) and v.name == TOML_DATETIME


_DT_OK = re.compile(r"^\d{4}-\d{2}-\d{2}([Tt ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?([Zz]|[+-]\d{2}:\d{2})?)?$|^\d{2}:\d{2}(:\d{2}(\.\d+)?)?$")


def _dt_text(v: Struct) -> str:
    fields = dict(v.fields)
    if set(fields) != {"kind", "text"} or not isinstance(fields["text"], Str) or not isinstance(fields["kind"], Str):
        raise _Fail("toml_bad_value", "malformed TomlDateTime struct")
    text = fields["text"].text
    if not _DT_OK.match(text):
        raise _Fail("toml_bad_value", f"not a TOML date/time literal: {text!r}")
    try:
        tomllib.loads("x = " + text)
    except tomllib.TOMLDecodeError:
        raise _Fail("toml_bad_value", f"not a valid TOML date/time: {text!r}")
    return text


def _key(k: Any) -> str:
    if not isinstance(k, Str):
        raise _Fail("toml_bad_key", f"TOML keys must be Str, got {type(k).__name__}")
    return k.text if _BARE_KEY.match(k.text) else _string(k.text)


_ESC = {"\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r", '"': '\\"', "\\": "\\\\"}


def _string(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch in _ESC:
            out.append(_ESC[ch])
        elif o < 0x20 or o == 0x7F:
            out.append(f"\\u{o:04X}")
        elif 0xD800 <= o <= 0xDFFF:
            raise _Fail("toml_bad_value", "string contains a lone surrogate")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _inline(v: Any) -> str:
    if isinstance(v, Str):
        return _string(v.text)
    if isinstance(v, Bool):
        return "true" if v.n else "false"
    if isinstance(v, Int):
        if not _INT_MIN <= v.n <= _INT_MAX:
            raise _Fail("toml_int_range", f"integer {v.n} does not fit TOML's signed 64-bit range")
        return str(v.n)
    if isinstance(v, Float):
        if math.isnan(v.n):
            return "nan"
        if math.isinf(v.n):
            return "inf" if v.n > 0 else "-inf"
        return repr(v.n)
    if _is_datetime(v):
        return _dt_text(v)
    if isinstance(v, List):
        return "[" + ", ".join(_inline(i) for i in v.items) + "]"
    if isinstance(v, Map):
        if not v.items:
            return "{}"
        return "{ " + ", ".join(f"{_key(k)} = {_inline(x)}" for k, x in v.items) + " }"
    raise _Fail("toml_bad_value", f"{type(v).__name__} has no TOML representation")


def _dotted(path: Sequence[str]) -> str:
    return ".".join(_key(Str(p)) for p in path)


def _emit_table(m: Map, path: list, out: list) -> None:
    scalars, tables, arrays = [], [], []
    for k, v in m.items:
        if not isinstance(k, Str):
            raise _Fail("toml_bad_key", f"TOML keys must be Str, got {type(k).__name__}")
        if isinstance(v, Map):
            tables.append((k.text, v))
        elif isinstance(v, List) and v.items and all(isinstance(i, Map) for i in v.items):
            arrays.append((k.text, v))
        else:
            scalars.append((k, v))
    for k, v in scalars:
        out.append(f"{_key(k)} = {_inline(v)}")
    for name, sub in tables:
        out.append("")
        out.append(f"[{_dotted(path + [name])}]")
        _emit_table(sub, path + [name], out)
    for name, arr in arrays:
        for elem in arr.items:
            out.append("")
            out.append(f"[[{_dotted(path + [name])}]]")
            _emit_table(elem, path + [name], out)


def toml_emit(doc: Any) -> Result:
    """Emit a ``Map`` as a TOML document."""
    try:
        if not isinstance(doc, Map):
            raise _Fail("toml_bad_type", f"a TOML document must be a Map, got {type(doc).__name__}")
        out: list = []
        _emit_table(doc, [], out)
        text = "\n".join(out).lstrip("\n")
        return ok(Str(text + "\n" if text else ""))
    except _Fail as exc:
        return exc.result()


# ====================================================================== file helpers
def _read(path: Any) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise _Fail("io_not_found", f"file not found: {path}")
    except UnicodeDecodeError as exc:
        raise _Fail("io_not_utf8", f"{path} is not valid UTF-8: {exc.reason}")
    except OSError as exc:
        raise _Fail("io_error", f"cannot read {path}: {exc.strerror or exc}")


def _write(path: Any, text: str) -> None:
    try:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    except OSError as exc:
        raise _Fail("io_error", f"cannot write {path}: {exc.strerror or exc}")


def csv_read_file(path: Any, **kw) -> Result:
    try:
        return csv_parse(_read(path), **kw)
    except _Fail as exc:
        return exc.result()


def toml_read_file(path: Any) -> Result:
    try:
        return toml_parse(_read(path))
    except _Fail as exc:
        return exc.result()


def csv_write_file(path: Any, rows: Any, **kw) -> Result:
    r = csv_emit(rows, **kw)
    if not r.ok:
        return r
    try:
        _write(path, r.value.text)
    except _Fail as exc:
        return exc.result()
    return ok(Int(len(r.value.text.encode("utf-8"))))


def toml_write_file(path: Any, doc: Any) -> Result:
    r = toml_emit(doc)
    if not r.ok:
        return r
    try:
        _write(path, r.value.text)
    except _Fail as exc:
        return exc.result()
    return ok(Int(len(r.value.text.encode("utf-8"))))


def main() -> None:
    r = csv_parse('name,qty\r\n"Doe, J",3\r\n')
    assert r.ok and from_value(r.value) == [{"name": "Doe, J", "qty": "3"}]
    t = toml_parse('title = "x"\n[a]\nb = [1, 2]\n')
    assert t.ok and toml_parse(toml_emit(t.value).value.text).value == t.value
    print("WHISP-097_OK")
    print("PASS")


if __name__ == "__main__":
    main()
