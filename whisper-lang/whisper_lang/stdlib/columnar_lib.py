"""WHISP-451: std.parquet_lite - columnar binary table serialization.

A small Parquet-inspired columnar format (``WCOL1``) with per-column
type tags, null bitmaps, dictionary encoding for strings, optional
zlib-compressed column payloads, and a CRC32 trailer that detects
corruption:

>>> write_table("t.wcol", {"id": [1, 2], "name": ["ada", "bo"], "ok": [True, None]})
... read_table("t.wcol")
{'id': [1, 2], 'name': ['ada', 'bo'], 'ok': [True, None]}

Types: ``i`` int64, ``f`` float64, ``b`` bool (bit-packed), ``s``
dictionary-encoded strings.  Type inference promotes int+float mixes
to float64 and any other mix to strings (``None`` always round-trips
through the null bitmap).  Honestly "lite": no row groups, no
statistics beyond the CRC, no nested types.
"""
from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Optional, Sequence, Union

__all__ = ["write_table", "read_table", "from_rows", "to_rows", "ColumnarError"]

MAGIC = b"WCOL1\x00"
_TAGS = ("i", "f", "b", "s")


class ColumnarError(ValueError):
    pass


# --------------------------------------------------------------------------
# type inference
# --------------------------------------------------------------------------
def _infer_column(values: list) -> tuple:
    """(tag, normalized_values)"""
    kinds = set()
    for v in values:
        if v is None:
            continue
        if isinstance(v, bool):
            kinds.add("b")
        elif isinstance(v, int):
            kinds.add("i")
        elif isinstance(v, float):
            kinds.add("f")
        elif isinstance(v, str):
            kinds.add("s")
        else:
            kinds.add("s")  # anything else stringifies
    if not kinds:
        return "s", [None if v is None else str(v) for v in values]
    if kinds == {"b"}:
        return "b", values
    if kinds == {"i"}:
        return "i", values
    if kinds <= {"i", "f"}:
        return "f", [None if v is None else float(v) for v in values]
    if kinds == {"s"}:
        return "s", values
    return "s", [None if v is None else str(v) for v in values]


# --------------------------------------------------------------------------
# encode / decode
# --------------------------------------------------------------------------
def _null_bitmap(values: list) -> bytes:
    out = bytearray((len(values) + 7) // 8)
    for i, v in enumerate(values):
        if v is None:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _encode_payload(tag: str, values: list) -> bytes:
    bitmap = _null_bitmap(values)
    present = [v for v in values if v is not None]
    if tag == "i":
        body = struct.pack(f"<{len(values)}q", *(0 if v is None else int(v) for v in values))
    elif tag == "f":
        body = struct.pack(f"<{len(values)}d", *(0.0 if v is None else float(v) for v in values))
    elif tag == "b":
        packed = bytearray((len(values) + 7) // 8)
        for i, v in enumerate(values):
            if v:
                packed[i >> 3] |= 1 << (i & 7)
        body = bytes(packed)
    else:  # dictionary-encoded strings
        dictionary: list = []
        index: dict = {}
        codes = []
        for v in values:
            if v is None:
                codes.append(0)
                continue
            s = v if isinstance(v, str) else str(v)
            if s not in index:
                index[s] = len(dictionary)
                dictionary.append(s)
            codes.append(index[s])
        parts = [struct.pack("<I", len(dictionary))]
        for s in dictionary:
            encoded = s.encode("utf-8")
            parts.append(struct.pack("<I", len(encoded)))
            parts.append(encoded)
        parts.append(struct.pack(f"<{len(values)}I", *codes))
        body = b"".join(parts)
    return bitmap + body


def _decode_payload(tag: str, payload: bytes, nrows: int) -> list:
    bitmap = payload[:(nrows + 7) // 8]
    body = payload[len(bitmap):]
    is_null = [(bitmap[i >> 3] >> (i & 7)) & 1 == 1 for i in range(nrows)]
    if tag == "i":
        vals = list(struct.unpack(f"<{nrows}q", body[:8 * nrows]))
        return [None if null else v for null, v in zip(is_null, vals)]
    if tag == "f":
        vals = list(struct.unpack(f"<{nrows}d", body[:8 * nrows]))
        return [None if null else v for null, v in zip(is_null, vals)]
    if tag == "b":
        return [None if is_null[i] else bool((body[i >> 3] >> (i & 7)) & 1)
                for i in range(nrows)]
    # strings
    (count,) = struct.unpack_from("<I", body, 0)
    pos = 4
    dictionary = []
    for _ in range(count):
        (length,) = struct.unpack_from("<I", body, pos)
        pos += 4
        dictionary.append(body[pos:pos + length].decode("utf-8"))
        pos += length
    codes = struct.unpack_from(f"<{nrows}I", body, pos)
    return [None if is_null[i] else dictionary[codes[i]] for i in range(nrows)]


def write_table(path: Union[str, Path], columns: dict) -> str:
    """Serialize a columnar table {name: values} to `path`. Returns path."""
    if not isinstance(columns, dict):
        raise ColumnarError(f"columns must be a dict, got {type(columns).__name__}")
    names = list(columns.keys())
    for name in names:
        if not isinstance(name, str) or not name:
            raise ColumnarError(f"column names must be non-empty strings, got {name!r}")
    lengths = {len(v) for v in columns.values()}
    if len(lengths) > 1:
        raise ColumnarError(f"ragged columns: lengths {sorted(lengths)}")
    nrows = lengths.pop() if lengths else 0

    out = bytearray()
    out += MAGIC
    out += struct.pack("<II", len(names), nrows)
    for name in names:
        values = list(columns[name])
        tag, normalized = _infer_column(values)
        payload = _encode_payload(tag, normalized)
        compressed = zlib.compress(payload, 6)
        flag = 1 if len(compressed) < len(payload) else 0
        blob = compressed if flag else payload
        name_bytes = name.encode("utf-8")
        out += struct.pack("<I", len(name_bytes)) + name_bytes
        out += tag.encode("ascii")
        out += struct.pack("<B", flag)
        out += struct.pack("<Q", len(blob)) + blob
    out += struct.pack("<I", zlib.crc32(bytes(out)) & 0xFFFFFFFF)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(out))
    return str(p)


def read_table(path: Union[str, Path]) -> dict:
    """Read a WCOL1 file back into {name: values}. Verifies CRC32."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ColumnarError(f"cannot read {path}: {exc}") from exc
    if len(data) < len(MAGIC) + 8 + 4 or not data.startswith(MAGIC):
        raise ColumnarError("not a WCOL1 file (bad magic)")
    body, trailer = data[:-4], data[-4:]
    (stored_crc,) = struct.unpack("<I", trailer)
    if stored_crc != (zlib.crc32(body) & 0xFFFFFFFF):
        raise ColumnarError("CRC32 mismatch: file is corrupt or truncated")
    pos = len(MAGIC)
    try:
        ncols, nrows = struct.unpack_from("<II", body, pos)
        pos += 8
        columns: dict = {}
        order: list = []
        for _ in range(ncols):
            (name_len,) = struct.unpack_from("<I", body, pos)
            pos += 4
            name = body[pos:pos + name_len].decode("utf-8")
            pos += name_len
            tag = chr(body[pos]); pos += 1
            if tag not in _TAGS:
                raise ColumnarError(f"unknown column type tag {tag!r}")
            flag = body[pos]; pos += 1
            (blob_len,) = struct.unpack_from("<Q", body, pos)
            pos += 8
            blob = body[pos:pos + blob_len]
            if len(blob) != blob_len:
                raise ColumnarError("truncated column payload")
            pos += blob_len
            payload = zlib.decompress(blob) if flag == 1 else blob
            columns[name] = _decode_payload(tag, payload, nrows)
            order.append(name)
    except (struct.error, UnicodeDecodeError, zlib.error, IndexError) as exc:
        raise ColumnarError(f"corrupt WCOL1 file: {exc}") from exc
    return {name: columns[name] for name in order}


# --------------------------------------------------------------------------
# row helpers
# --------------------------------------------------------------------------
def from_rows(rows: Sequence[dict], columns: Optional[Sequence[str]] = None) -> dict:
    """Transpose row dicts into a columnar dict (missing keys -> None)."""
    rows = list(rows)
    if columns is None:
        cols: list = []
        for row in rows:
            for key in row:
                if key not in cols:
                    cols.append(key)
        columns = cols
    return {c: [row.get(c) for row in rows] for c in columns}


def to_rows(columns: dict) -> list:
    """Transpose a columnar dict back into row dicts."""
    lengths = {len(v) for v in columns.values()}
    if len(lengths) > 1:
        raise ColumnarError(f"ragged columns: lengths {sorted(lengths)}")
    n = lengths.pop() if lengths else 0
    names = list(columns.keys())
    return [{name: columns[name][i] for name in names} for i in range(n)]
