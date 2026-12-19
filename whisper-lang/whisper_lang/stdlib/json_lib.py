"""Whisper stdlib: JSON parser, serializer & typed struct codec (WHISP-085).

Everything returns a ``Result`` (``whisper_lang.vm.values``) instead of raising:
``Result(True, value)`` or ``Result(False, Map{code, message, line, column, path})``.

**Parser** - written from scratch to RFC 8259 and deliberately strict: no comments, no trailing commas, no single
quotes, no leading zeros, no unescaped control characters, no ``NaN``/``Infinity`` (unless ``allow_nan``), lone
surrogate escapes rejected, duplicate object keys an error (or ``duplicate_keys="last"``), nesting capped by
``max_depth``, trailing data after the value rejected.  A leading UTF-8 BOM is skipped.  Mapping to Whisper values:
object -> ``Map``, array -> ``List``, string -> ``Str``, integer literal -> ``Int`` (unbounded), other number ->
``Float``, ``true``/``false`` -> ``Bool``, ``null`` -> ``Option(None)``.

**Serializer** - ``json_stringify(value, indent=None, ensure_ascii=False)``: ``Struct`` -> object in declared field order,
``Option`` -> value or ``null``, ``Enum`` -> serde-style externally tagged, non-finite floats rejected.

**Typed codec** - a schema (``T_INT``, ``T_STR``, ``Opt(...)``, ``Seq(...)``, ``Dict(...)``, ``StructT(...)``,
``EnumT(...)``) drives ``json_encode`` / ``json_decode`` between typed Whisper structs and JSON text, validating shape on
the way in and out and reporting the JSON path of the first problem (``$.items[2].name``).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from whisper_lang.vm.values import Bool, Enum, Float, Int, List, Map, Option, Result, Str, Struct, wmap

__all__ = ["json_parse", "json_stringify", "json_encode", "json_decode", "json_read_file", "json_write_file",
           "T_INT", "T_FLOAT", "T_BOOL", "T_STR", "Opt", "Seq", "Dict", "StructT", "EnumT", "ok", "err"]

DEFAULT_MAX_DEPTH = 256


# ====================================================================== Result helpers
def ok(value: Any) -> Result:
    return Result(True, value)


def err(code: str, message: str, line: int = 0, column: int = 0, path: str = "") -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message)), (Str("line"), Int(line)),
                               (Str("column"), Int(column)), (Str("path"), Str(path))]))


class _Fail(Exception):
    def __init__(self, code: str, message: str, pos: Optional[int] = None, path: str = "") -> None:
        super().__init__(message)
        self.code, self.message, self.pos, self.path = code, message, pos, path


def _fail_result(exc: _Fail, text: Optional[str] = None) -> Result:
    line = col = 0
    if exc.pos is not None and text is not None:
        pos = min(exc.pos, len(text))
        line = text.count("\n", 0, pos) + 1
        col = pos - (text.rfind("\n", 0, pos) + 1) + 1
    return err(exc.code, exc.message, line, col, exc.path)


# ====================================================================== parser
_WS = " \t\n\r"
_NUM = re.compile(r"-?(?:0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")
_STR_RUN = re.compile(r'[^"\\\x00-\x1f]*')
_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_HEX4 = re.compile(r"[0-9a-fA-F]{4}")


class _Parser:
    def __init__(self, text: str, max_depth: int, allow_nan: bool, duplicate_keys: str) -> None:
        self.s, self.n = text, len(text)
        self.max_depth, self.allow_nan, self.dups = max_depth, allow_nan, duplicate_keys

    def ws(self, i: int) -> int:
        s, n = self.s, self.n
        while i < n and s[i] in _WS:
            i += 1
        return i

    def value(self, i: int, depth: int) -> tuple:
        s = self.s
        i = self.ws(i)
        if i >= self.n:
            raise _Fail("json_syntax", "unexpected end of input, expected a value", i)
        c = s[i]
        if c == "{":
            return self.obj(i, depth)
        if c == "[":
            return self.arr(i, depth)
        if c == '"':
            return self.string(i)
        if self.allow_nan and s.startswith("-Infinity", i):
            return Float(-math.inf), i + 9
        if c == "-" or c.isdigit():
            return self.number(i)
        for lit, val in (("true", Bool(True)), ("false", Bool(False)), ("null", Option(None))):
            if s.startswith(lit, i):
                return val, i + len(lit)
        if self.allow_nan:
            for lit, num in (("NaN", math.nan), ("Infinity", math.inf)):
                if s.startswith(lit, i):
                    return Float(num), i + len(lit)
        raise _Fail("json_syntax", f"unexpected character {c!r}", i)

    def number(self, i: int) -> tuple:
        m = _NUM.match(self.s, i)
        if not m:
            raise _Fail("json_bad_number", "malformed number", i)
        text = m.group(0)
        end = m.end()
        # whatever follows a complete number must not look like more number: catches 01, 1., 1e, 1.5.2, 1-2, 1+
        if end < self.n and self.s[end] in "0123456789.eE+-":
            raise _Fail("json_bad_number", f"malformed number near {self.s[i:end + 1]!r}", i)
        if m.group(1) is None and m.group(2) is None:
            return Int(int(text)), end
        f = float(text)
        if math.isinf(f):
            raise _Fail("json_bad_number", f"number {text!r} is out of the finite float range", i)
        return Float(f), end

    def string(self, i: int) -> tuple:
        s, start = self.s, i
        i += 1
        parts: list = []
        while True:
            m = _STR_RUN.match(s, i)
            parts.append(m.group(0))
            i = m.end()
            if i >= self.n:
                raise _Fail("json_unterminated_string", "string is never closed", start)
            c = s[i]
            if c == '"':
                return Str("".join(parts)), i + 1
            if c == "\\":
                if i + 1 >= self.n:
                    raise _Fail("json_unterminated_string", "string is never closed", start)
                e = s[i + 1]
                if e in _ESC:
                    parts.append(_ESC[e]); i += 2
                elif e == "u":
                    if not _HEX4.fullmatch(s, i + 2, i + 6):
                        raise _Fail("json_bad_escape", "\\u needs exactly four hex digits", i)
                    cp = int(s[i + 2:i + 6], 16)
                    i += 6
                    if 0xD800 <= cp <= 0xDBFF:
                        if s.startswith("\\u", i) and _HEX4.fullmatch(s, i + 2, i + 6):
                            lo = int(s[i + 2:i + 6], 16)
                            if 0xDC00 <= lo <= 0xDFFF:
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                                i += 6
                            else:
                                raise _Fail("json_bad_escape", "high surrogate not followed by a low surrogate", i - 6)
                        else:
                            raise _Fail("json_bad_escape", "lone high surrogate escape", i - 6)
                    elif 0xDC00 <= cp <= 0xDFFF:
                        raise _Fail("json_bad_escape", "lone low surrogate escape", i - 6)
                    parts.append(chr(cp))
                else:
                    raise _Fail("json_bad_escape", f"invalid escape \\{e}", i)
            else:
                raise _Fail("json_syntax", f"unescaped control character U+{ord(c):04X} in string", i)

    def arr(self, i: int, depth: int) -> tuple:
        if depth >= self.max_depth:
            raise _Fail("json_depth", f"nesting deeper than max_depth={self.max_depth}", i)
        items: list = []
        i = self.ws(i + 1)
        if i < self.n and self.s[i] == "]":
            return List(()), i + 1
        while True:
            v, i = self.value(i, depth + 1)
            items.append(v)
            i = self.ws(i)
            if i >= self.n:
                raise _Fail("json_syntax", "unterminated array", i)
            if self.s[i] == ",":
                i = self.ws(i + 1)
                if i < self.n and self.s[i] == "]":
                    raise _Fail("json_syntax", "trailing comma in array", i)
                continue
            if self.s[i] == "]":
                return List(tuple(items)), i + 1
            raise _Fail("json_syntax", f"expected ',' or ']' but found {self.s[i]!r}", i)

    def obj(self, i: int, depth: int) -> tuple:
        if depth >= self.max_depth:
            raise _Fail("json_depth", f"nesting deeper than max_depth={self.max_depth}", i)
        pairs: dict = {}
        i = self.ws(i + 1)
        if i < self.n and self.s[i] == "}":
            return Map(()), i + 1
        while True:
            if i >= self.n or self.s[i] != '"':
                what = "end of input" if i >= self.n else repr(self.s[i])
                raise _Fail("json_syntax", f"expected a string key but found {what}", i)
            key, i = self.string(i)
            key_pos = i
            i = self.ws(i)
            if i >= self.n or self.s[i] != ":":
                raise _Fail("json_syntax", "expected ':' after object key", i)
            v, i = self.value(i + 1, depth + 1)
            if key.text in pairs and self.dups == "error":
                raise _Fail("json_duplicate_key", f"duplicate object key {key.text!r}", key_pos)
            pairs[key.text] = v
            i = self.ws(i)
            if i >= self.n:
                raise _Fail("json_syntax", "unterminated object", i)
            if self.s[i] == ",":
                i = self.ws(i + 1)
                if i < self.n and self.s[i] == "}":
                    raise _Fail("json_syntax", "trailing comma in object", i)
                continue
            if self.s[i] == "}":
                return wmap([(Str(k), v) for k, v in pairs.items()]), i + 1
            raise _Fail("json_syntax", f"expected ',' or '}}' but found {self.s[i]!r}", i)


def json_parse(text: Any, *, max_depth: int = DEFAULT_MAX_DEPTH, allow_nan: bool = False,
               duplicate_keys: str = "error") -> Result:
    """Parse JSON text into Whisper values."""
    if not isinstance(text, str):
        return err("json_bad_type", f"json text must be str, got {type(text).__name__}")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        return err("json_bad_option", "max_depth must be an int >= 1")
    if duplicate_keys not in ("error", "last"):
        return err("json_bad_option", "duplicate_keys must be 'error' or 'last'")
    if text.startswith("﻿"):
        text = text[1:]
    p = _Parser(text, max_depth, bool(allow_nan), duplicate_keys)
    try:
        v, i = p.value(0, 0)
        i = p.ws(i)
        if i < len(text):
            raise _Fail("json_trailing_data", f"unexpected data after the JSON value: {text[i:i + 10]!r}", i)
        return ok(v)
    except _Fail as exc:
        return _fail_result(exc, text)
    except RecursionError:
        return err("json_depth", "nesting is too deep for this runtime")


# ====================================================================== serializer
_OUT_ESC = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _quote(s: str, ensure_ascii: bool) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch in _OUT_ESC:
            out.append(_OUT_ESC[ch])
        elif o < 0x20:
            out.append(f"\\u{o:04x}")
        elif 0xD800 <= o <= 0xDFFF:
            raise _Fail("json_bad_value", "string contains a lone surrogate and cannot be encoded as JSON")
        elif ensure_ascii and o > 0x7E:           # ensure_ascii output is printable ASCII only, so DEL (0x7F) is escaped too
            if o > 0xFFFF:
                o -= 0x10000
                out.append(f"\\u{0xD800 + (o >> 10):04x}\\u{0xDC00 + (o & 0x3FF):04x}")
            else:
                out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _dump(v: Any, indent: Optional[int], level: int, ensure_ascii: bool, allow_nan: bool, path: str) -> str:
    def nl(lvl: int) -> str:
        return "\n" + " " * (indent * lvl) if indent else ""
    sep = ": " if indent else ":"
    if isinstance(v, Str):
        return _quote(v.text, ensure_ascii)
    if isinstance(v, Bool):
        return "true" if v.n else "false"
    if isinstance(v, Int):
        return str(v.n)
    if isinstance(v, Float):
        if math.isnan(v.n) or math.isinf(v.n):
            if not allow_nan:
                raise _Fail("json_non_finite", f"{v.n!r} has no JSON representation", path=path)
            return "NaN" if math.isnan(v.n) else ("Infinity" if v.n > 0 else "-Infinity")
        return repr(v.n)
    if isinstance(v, Option):
        return "null" if v.value is None else _dump(v.value, indent, level, ensure_ascii, allow_nan, path)
    if isinstance(v, List):
        if not v.items:
            return "[]"
        inner = (("," + nl(level + 1)) if indent else ",").join(
            _dump(x, indent, level + 1, ensure_ascii, allow_nan, f"{path}[{i}]") for i, x in enumerate(v.items))
        return "[" + nl(level + 1) + inner + nl(level) + "]"
    if isinstance(v, (Map, Struct)):
        if isinstance(v, Map):
            for k, _ in v.items:
                if not isinstance(k, Str):
                    raise _Fail("json_bad_key", f"JSON object keys must be Str, got {type(k).__name__}", path=path)
            pairs = [(k.text, x) for k, x in v.items]
        else:
            pairs = list(v.fields)
        if not pairs:
            return "{}"
        inner = (("," + nl(level + 1)) if indent else ",").join(
            f"{_quote(k, ensure_ascii)}{sep}{_dump(x, indent, level + 1, ensure_ascii, allow_nan, f'{path}.{k}')}" for k, x in pairs)
        return "{" + nl(level + 1) + inner + nl(level) + "}"
    if isinstance(v, Enum):
        if not v.payload:
            return _quote(v.variant, ensure_ascii)
        body = (v.payload[0] if len(v.payload) == 1 else List(v.payload))
        return _dump(wmap([(Str(v.variant), body)]), indent, level, ensure_ascii, allow_nan, path)
    raise _Fail("json_bad_value", f"{type(v).__name__} has no JSON representation", path=path)


def json_stringify(value: Any, *, indent: Optional[int] = None, ensure_ascii: bool = False, allow_nan: bool = False) -> Result:
    """Serialize a Whisper value as JSON text (compact by default, ``indent=n`` for pretty output)."""
    if indent is not None and (isinstance(indent, bool) or not isinstance(indent, int) or not 0 <= indent <= 16):
        return err("json_bad_option", "indent must be an int between 0 and 16")
    try:
        return ok(Str(_dump(value, indent or None, 0, ensure_ascii, allow_nan, "$")))
    except _Fail as exc:
        return err(exc.code, exc.message, path=exc.path or "$")
    except RecursionError:
        return err("json_depth", "value is nested too deeply to serialize")


# ====================================================================== typed schemas
@dataclass(frozen=True)
class _Prim:
    name: str


T_INT, T_FLOAT, T_BOOL, T_STR = _Prim("Int"), _Prim("Float"), _Prim("Bool"), _Prim("Str")


@dataclass(frozen=True)
class Opt:
    inner: Any


@dataclass(frozen=True)
class Seq:
    inner: Any


@dataclass(frozen=True)
class Dict:
    inner: Any


@dataclass(frozen=True)
class StructT:
    name: str
    fields: tuple          # ((field name, schema), ...)

    def __init__(self, name: str, fields: Sequence) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "fields", tuple((str(n), s) for n, s in fields))
        if len({n for n, _ in self.fields}) != len(self.fields):
            raise ValueError(f"struct {name!r} declares a field twice")


@dataclass(frozen=True)
class EnumT:
    name: str
    variants: tuple        # ((variant name, (payload schemas...)), ...)

    def __init__(self, name: str, variants: Sequence) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "variants", tuple((str(n), tuple(p)) for n, p in variants))
        if len({n for n, _ in self.variants}) != len(self.variants):
            raise ValueError(f"enum {name!r} declares a variant twice")


def _describe(schema: Any) -> str:
    if isinstance(schema, _Prim):
        return schema.name
    if isinstance(schema, Opt):
        return f"Option<{_describe(schema.inner)}>"
    if isinstance(schema, Seq):
        return f"List<{_describe(schema.inner)}>"
    if isinstance(schema, Dict):
        return f"Map<Str, {_describe(schema.inner)}>"
    if isinstance(schema, (StructT, EnumT)):
        return schema.name
    return repr(schema)


def _kind(v: Any) -> str:
    return type(v).__name__


# -- schema + Whisper value -> JSON-shaped Whisper value (encode)
def _to_json_shape(v: Any, schema: Any, path: str) -> Any:
    def bad(want: str) -> _Fail:
        return _Fail("json_type_mismatch", f"expected {want}, found {_kind(v)}", path=path)
    if isinstance(schema, _Prim):
        want = {"Int": Int, "Float": (Float, Int), "Bool": Bool, "Str": Str}[schema.name]
        if isinstance(v, Bool) and schema.name != "Bool":
            raise bad(schema.name)
        if not isinstance(v, want):
            raise bad(schema.name)
        return Float(float(v.n)) if schema.name == "Float" and isinstance(v, Int) else v
    if isinstance(schema, Opt):
        if not isinstance(v, Option):
            raise bad(_describe(schema))
        return Option(None) if v.value is None else _to_json_shape(v.value, schema.inner, path)
    if isinstance(schema, Seq):
        if not isinstance(v, List):
            raise bad(_describe(schema))
        return List(tuple(_to_json_shape(x, schema.inner, f"{path}[{i}]") for i, x in enumerate(v.items)))
    if isinstance(schema, Dict):
        if not isinstance(v, Map):
            raise bad(_describe(schema))
        return Map(tuple((k, _to_json_shape(x, schema.inner, f"{path}.{k.text}")) for k, x in v.items))
    if isinstance(schema, StructT):
        if not isinstance(v, Struct) or v.name != schema.name:
            raise bad(f"struct {schema.name}")
        have = dict(v.fields)
        extra = [k for k in have if k not in dict(schema.fields)]
        if extra:
            raise _Fail("json_unknown_field", f"struct {schema.name} has undeclared field {extra[0]!r}", path=path)
        out = []
        for fname, fschema in schema.fields:
            if fname not in have:
                raise _Fail("json_missing_field", f"struct {schema.name} is missing field {fname!r}", path=path)
            out.append((fname, _to_json_shape(have[fname], fschema, f"{path}.{fname}")))
        return Struct(schema.name, tuple(out))
    if isinstance(schema, EnumT):
        if not isinstance(v, Enum) or v.type_name != schema.name:
            raise bad(f"enum {schema.name}")
        variants = dict(schema.variants)
        if v.variant not in variants:
            raise _Fail("json_unknown_variant", f"enum {schema.name} has no variant {v.variant!r}", path=path)
        payload_schemas = variants[v.variant]
        if len(v.payload) != len(payload_schemas):
            raise _Fail("json_type_mismatch", f"variant {v.variant} takes {len(payload_schemas)} value(s), got {len(v.payload)}", path=path)
        shaped = tuple(_to_json_shape(x, s, f"{path}.{v.variant}[{i}]") for i, (x, s) in enumerate(zip(v.payload, payload_schemas)))
        return Enum(schema.name, v.variant, shaped)
    raise _Fail("json_bad_schema", f"unsupported schema {schema!r}", path=path)


def json_encode(value: Any, schema: Any, *, indent: Optional[int] = None, ensure_ascii: bool = False) -> Result:
    """Validate ``value`` against ``schema`` and serialize it."""
    try:
        shaped = _to_json_shape(value, schema, "$")
    except _Fail as exc:
        return err(exc.code, exc.message, path=exc.path)
    return json_stringify(shaped, indent=indent, ensure_ascii=ensure_ascii)


# -- JSON Whisper value + schema -> typed value (decode)
def _from_json_shape(v: Any, schema: Any, path: str, unknown: str) -> Any:
    def bad(want: str) -> _Fail:
        found = {"Int": "an integer", "Float": "a number", "Bool": "a boolean", "Str": "a string", "List": "an array",
                 "Map": "an object", "Option": "null"}.get(_kind(v), _kind(v))
        return _Fail("json_type_mismatch", f"expected {want}, found {found}", path=path)
    if isinstance(schema, _Prim):
        if schema.name == "Int" and isinstance(v, Int):
            return v
        if schema.name == "Float" and isinstance(v, (Float, Int)):
            return Float(float(v.n))
        if schema.name == "Bool" and isinstance(v, Bool):
            return v
        if schema.name == "Str" and isinstance(v, Str):
            return v
        raise bad(schema.name)
    if isinstance(schema, Opt):
        if isinstance(v, Option) and v.value is None:
            return Option(None)
        return Option(_from_json_shape(v, schema.inner, path, unknown))
    if isinstance(schema, Seq):
        if not isinstance(v, List):
            raise bad(_describe(schema))
        return List(tuple(_from_json_shape(x, schema.inner, f"{path}[{i}]", unknown) for i, x in enumerate(v.items)))
    if isinstance(schema, Dict):
        if not isinstance(v, Map):
            raise bad(_describe(schema))
        return Map(tuple((k, _from_json_shape(x, schema.inner, f"{path}.{k.text}", unknown)) for k, x in v.items))
    if isinstance(schema, StructT):
        if not isinstance(v, Map):
            raise bad(f"object for struct {schema.name}")
        have = {k.text: x for k, x in v.items}
        declared = dict(schema.fields)
        if unknown == "error":
            for k in have:
                if k not in declared:
                    raise _Fail("json_unknown_field", f"unknown field {k!r} for struct {schema.name}", path=f"{path}.{k}")
        out = []
        for fname, fschema in schema.fields:
            if fname in have:
                out.append((fname, _from_json_shape(have[fname], fschema, f"{path}.{fname}", unknown)))
            elif isinstance(fschema, Opt):
                out.append((fname, Option(None)))
            else:
                raise _Fail("json_missing_field", f"missing required field {fname!r} for struct {schema.name}", path=path)
        return Struct(schema.name, tuple(out))
    if isinstance(schema, EnumT):
        variants = dict(schema.variants)
        if isinstance(v, Str):
            if v.text not in variants:
                raise _Fail("json_unknown_variant", f"{v.text!r} is not a variant of enum {schema.name}", path=path)
            if variants[v.text]:
                raise _Fail("json_type_mismatch", f"variant {v.text} carries data and must be written as an object", path=path)
            return Enum(schema.name, v.text, ())
        if isinstance(v, Map) and len(v.items) == 1:
            (k, body), = v.items
            if k.text not in variants:
                raise _Fail("json_unknown_variant", f"{k.text!r} is not a variant of enum {schema.name}", path=path)
            pschemas = variants[k.text]
            if not pschemas:
                raise _Fail("json_type_mismatch", f"variant {k.text} carries no data and must be written as a string", path=path)
            items = body.items if len(pschemas) > 1 else (body,)
            if len(pschemas) > 1 and (not isinstance(body, List) or len(body.items) != len(pschemas)):
                raise _Fail("json_type_mismatch", f"variant {k.text} needs an array of {len(pschemas)} values", path=f"{path}.{k.text}")
            return Enum(schema.name, k.text, tuple(_from_json_shape(x, s, f"{path}.{k.text}[{i}]", unknown)
                                                   for i, (x, s) in enumerate(zip(items, pschemas))))
        raise bad(f"enum {schema.name} (a variant name or a one-key object)")
    raise _Fail("json_bad_schema", f"unsupported schema {schema!r}", path=path)


def json_decode(text: Any, schema: Any, *, unknown_fields: str = "error", max_depth: int = DEFAULT_MAX_DEPTH) -> Result:
    """Parse ``text`` and convert it to the typed Whisper value described by ``schema``."""
    if unknown_fields not in ("error", "ignore"):
        return err("json_bad_option", "unknown_fields must be 'error' or 'ignore'")
    r = json_parse(text, max_depth=max_depth)
    if not r.ok:
        return r
    try:
        return ok(_from_json_shape(r.value, schema, "$", unknown_fields))
    except _Fail as exc:
        return err(exc.code, exc.message, path=exc.path)


# ====================================================================== files
def json_read_file(path: Any, **kw) -> Result:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return err("io_not_found", f"file not found: {path}")
    except UnicodeDecodeError as exc:
        return err("io_not_utf8", f"{path} is not valid UTF-8: {exc.reason}")
    except OSError as exc:
        return err("io_error", f"cannot read {path}: {exc.strerror or exc}")
    return json_parse(text, **kw)


def json_write_file(path: Any, value: Any, **kw) -> Result:
    r = json_stringify(value, **kw)
    if not r.ok:
        return r
    try:
        Path(path).write_text(r.value.text, encoding="utf-8", newline="")
    except OSError as exc:
        return err("io_error", f"cannot write {path}: {exc.strerror or exc}")
    return ok(Int(len(r.value.text.encode("utf-8"))))


def main() -> None:
    point = StructT("Point", [("x", T_INT), ("y", T_INT), ("label", Opt(T_STR))])
    v = Struct("Point", (("x", Int(1)), ("y", Int(2)), ("label", Option(None))))
    enc = json_encode(v, point)
    assert enc.ok and enc.value.text == '{"x":1,"y":2,"label":null}'
    assert json_decode(enc.value.text, point).value == v
    assert not json_parse("[1,]").ok
    print("WHISP-085_OK")
    print("PASS")


if __name__ == "__main__":
    main()
