"""SILICON-086: Zero-copy mmap GGUF v2/v3 metadata & tensor-offset parser.

Reads GGUF files straight from an ``mmap`` (no copies into Python
bytes): the header/metadata/tensor-info table is parsed from the
mapping, tensor payloads are exposed as memoryviews *into* the mmap
(zero-copy - writing through the file is visible), and absolute file
offsets are computed from the stored relative offsets plus the
alignment-padded data start.  Supports GGUF versions 2 and 3,
all metadata value types (including arrays), and tensor byte-size
derivation for the common quantized block layouts.

Zero llama.cpp dependency.
"""
from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Union

__all__ = [
    "GgufReaderV2", "GgufFile", "TensorInfo", "GgufParseError",
    "tensor_nbytes", "TYPE_NAMES",
]

# GGML type id -> (name, block_elems, block_bytes) for size derivation.
# block_bytes=None marks types whose size this reader does not derive
# (offsets in the file remain authoritative).
TYPE_TABLE = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36), 10: ("Q2_K", 16, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 30: ("BF16", 1, 2),
}
TYPE_NAMES = {tid: name for tid, (name, _, _) in TYPE_TABLE.items()}

# GGUF metadata value types
_MT_UINT8, _MT_INT8, _MT_UINT16, _MT_INT16 = 0, 1, 2, 3
_MT_UINT32, _MT_INT32, _MT_FLOAT32, _MT_BOOL = 4, 5, 6, 7
_MT_STRING, _MT_ARRAY, _MT_UINT64, _MT_INT64, _MT_FLOAT64 = 8, 9, 10, 11, 12
_SCALARS = {
    _MT_UINT8: ("<B", 1), _MT_INT8: ("<b", 1), _MT_UINT16: ("<H", 2),
    _MT_INT16: ("<h", 2), _MT_UINT32: ("<I", 4), _MT_INT32: ("<i", 4),
    _MT_FLOAT32: ("<f", 4), _MT_BOOL: ("<B", 1), _MT_UINT64: ("<Q", 8),
    _MT_INT64: ("<q", 8), _MT_FLOAT64: ("<d", 8),
}


class GgufParseError(ValueError):
    pass


def tensor_nbytes(tensor_type: int, dims) -> int:
    """Derived byte size for a tensor from its GGML type and shape."""
    info = TYPE_TABLE.get(tensor_type)
    if info is None:
        raise GgufParseError(
            f"cannot derive byte size for GGML type {tensor_type} "
            f"({TYPE_NAMES.get(tensor_type, 'unknown')})")
    _, block_elems, block_bytes = info
    count = 1
    for d in dims:
        count *= int(d)
    if count % block_elems:
        raise GgufParseError(
            f"tensor of {count} elements is not a multiple of block size {block_elems}")
    return count // block_elems * block_bytes


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple
    type_id: int
    offset: int            # absolute file offset of the tensor data
    rel_offset: int        # offset stored in the file (from data start)

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.type_id, f"TYPE{self.type_id}")

    def nbytes(self) -> int:
        return tensor_nbytes(self.type_id, self.dims)


@dataclass(frozen=True)
class GgufFile:
    version: int
    alignment: int
    metadata: dict
    tensors: list
    data_start: int


class _Cursor:
    def __init__(self, mv: memoryview):
        self.mv = mv
        self.pos = 0

    def need(self, n: int):
        if self.pos + n > len(self.mv):
            raise GgufParseError(
                f"truncated GGUF at offset {self.pos} (need {n} bytes, "
                f"file is {len(self.mv)})")

    def bytes(self, n: int) -> bytes:
        self.need(n)
        out = bytes(self.mv[self.pos:self.pos + n])
        self.pos += n
        return out

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        self.need(size)
        values = struct.unpack_from(fmt, self.mv, self.pos)
        self.pos += size
        return values[0] if len(values) == 1 else values

    def string(self) -> str:
        length = self.unpack("<Q")
        try:
            return self.bytes(length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GgufParseError(f"invalid UTF-8 string at offset {self.pos}: {exc}") from exc

    def scalar(self, mtype: int):
        fmt, _ = _SCALARS[mtype]
        value = self.unpack(fmt)
        return bool(value) if mtype == _MT_BOOL else value

    def value(self, mtype: int):
        if mtype == _MT_STRING:
            return self.string()
        if mtype == _MT_ARRAY:
            elem_type = self.unpack("<I")
            count = self.unpack("<Q")
            if elem_type == _MT_STRING:
                return [self.string() for _ in range(count)]
            if elem_type not in _SCALARS:
                raise GgufParseError(f"unsupported array element type {elem_type}")
            return [self.scalar(elem_type) for _ in range(count)]
        if mtype not in _SCALARS:
            raise GgufParseError(f"unsupported metadata value type {mtype}")
        return self.scalar(mtype)


class GgufReaderV2:
    """Zero-copy mmap GGUF reader (versions 2 and 3)."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        if not self.path.is_file():
            raise GgufParseError(f"GGUF file not found: {self.path}")
        self._file = open(self.path, "rb")
        try:
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_COPY)
        except ValueError as exc:
            self._file.close()
            raise GgufParseError(f"cannot mmap {self.path}: {exc}") from exc
        self._view = memoryview(self._mmap)
        self._parsed: Optional[GgufFile] = None

    def close(self):
        try:
            self._view.release()
        except Exception:
            pass
        try:
            self._mmap.close()
        except Exception:
            pass  # exported child views may still be alive (caller releases them)
        try:
            self._file.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- parsing --
    def parse(self) -> GgufFile:
        if self._parsed is not None:
            return self._parsed
        cur = _Cursor(self._view)
        magic = cur.bytes(4)
        if magic != b"GGUF":
            raise GgufParseError(f"bad magic {magic!r}: not a GGUF file")
        version = cur.unpack("<I")
        if version not in (2, 3):
            raise GgufParseError(f"unsupported GGUF version {version} (expected 2 or 3)")
        tensor_count = cur.unpack("<Q")
        kv_count = cur.unpack("<Q")
        metadata: dict = {}
        for _ in range(kv_count):
            key = cur.string()
            mtype = cur.unpack("<I")
            metadata[key] = cur.value(mtype)
        try:
            alignment = int(metadata.get("general.alignment", 32))
        except (TypeError, ValueError) as exc:
            raise GgufParseError(f"invalid general.alignment: {exc}") from exc
        if alignment < 1 or alignment > 2**31:
            raise GgufParseError(f"invalid alignment {alignment}")
        pending = []
        for _ in range(tensor_count):
            name = cur.string()
            n_dims = cur.unpack("<I")
            dims = tuple(cur.unpack("<Q") for _ in range(n_dims))
            tensor_type = cur.unpack("<I")
            rel_offset = cur.unpack("<Q")
            pending.append((name, dims, tensor_type, rel_offset))
        data_start = -(-cur.pos // alignment) * alignment
        tensors = [TensorInfo(name, dims, tid, data_start + rel, rel)
                   for name, dims, tid, rel in pending]
        # Bounds validation (crash-resistance): every tensor's derived
        # byte range must lie inside the file, otherwise a truncated or
        # hostile file would parse and fail later inside a view slice.
        file_size = len(self._view)
        for t in tensors:
            try:
                end = t.offset + t.nbytes()
            except GgufParseError:
                continue  # unknown type: offsets stay authoritative, view guards below
            if t.offset < 0 or end > file_size:
                raise GgufParseError(
                    f"tensor {t.name!r} extends past end of file "
                    f"(offset {t.offset}, end {end}, file {file_size})")
        self._parsed = GgufFile(version, alignment, metadata, tensors, data_start)
        return self._parsed

    # -- accessors --
    @property
    def metadata(self) -> dict:
        return dict(self.parse().metadata)

    def tensor_names(self) -> list:
        return [t.name for t in self.parse().tensors]

    def get_tensor(self, name: str) -> TensorInfo:
        for t in self.parse().tensors:
            if t.name == name:
                return t
        raise GgufParseError(f"tensor {name!r} not found (have {self.tensor_names()})")

    def tensor_view(self, name: str) -> memoryview:
        """Zero-copy view of a tensor's bytes into the mmap."""
        info = self.get_tensor(name)
        return self._view[info.offset:info.offset + info.nbytes()]

    def tensor_bytes(self, name: str) -> bytes:
        return bytes(self.tensor_view(name))

    def raw_view(self) -> memoryview:
        return self._view
