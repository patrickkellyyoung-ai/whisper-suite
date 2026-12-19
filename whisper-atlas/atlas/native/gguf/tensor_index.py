"""GGUF tensor index & byte-offset alignment verifier.

Pillar 1 of Whisper ATLAS v3.0 Zero-Wrapper: native GGUF loading, no llama.cpp.

GGUF stores each tensor's data at an offset relative to a data section that
starts at the first alignment boundary after the header. This module:

  * parses the header and tensor descriptors (tensor data is never read),
  * computes absolute byte ranges for every tensor,
  * verifies that every tensor offset is aligned, every range lies inside the
    file, no two ranges overlap, and tensor names are unique,
  * provides name lookup for the loader.

The verifier returns a list of issues instead of stopping at the first one, so a
bad file is reported in full. Run directly for the self-test; a passing run
prints TENSOR_INDEX_PASS.
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32

# ggml tensor type id -> (name, bytes per block, elements per block).
GGML_BLOCKS: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256),
    20: ("IQ4_NL", 18, 32), 23: ("IQ4_XS", 136, 256), 24: ("I8", 1, 1),
    25: ("I16", 2, 1), 26: ("I32", 4, 1), 27: ("I64", 8, 1), 28: ("F64", 8, 1),
    30: ("BF16", 2, 1),
}

_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_T_STRING = 8
_T_ARRAY = 9


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("GGUF header truncated")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > 1 << 20:
            raise ValueError("GGUF string length implausible")
        return self.take(n).decode("utf-8")

    def value(self, vtype: int):
        if vtype == _T_STRING:
            return self.string()
        if vtype == _T_ARRAY:
            etype = self.unpack("<I")
            count = self.unpack("<Q")
            if count > 1 << 24:
                raise ValueError("GGUF array length implausible")
            return [self.value(etype) for _ in range(count)]
        if vtype in _SCALAR_FMT:
            return self.unpack(_SCALAR_FMT[vtype])
        raise ValueError(f"unknown GGUF metadata value type {vtype}")


@dataclass(frozen=True)
class TensorEntry:
    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    rel_offset: int      # offset relative to the data section
    abs_offset: int      # absolute byte offset in the file
    nbytes: int

    @property
    def end(self) -> int:
        return self.abs_offset + self.nbytes


@dataclass(frozen=True)
class TensorIndex:
    path: str
    file_size: int
    alignment: int
    data_start: int
    entries: Tuple[TensorEntry, ...]

    def get(self, name: str) -> TensorEntry:
        for e in self.entries:
            if e.name == name:
                return e
        raise KeyError(name)

    def names(self) -> List[str]:
        return [e.name for e in self.entries]


def _tensor_nbytes(ggml_type: int, n_elements: int, name: str) -> int:
    if ggml_type not in GGML_BLOCKS:
        raise ValueError(f"tensor {name}: unsupported ggml type {ggml_type}")
    type_name, block_bytes, block_elems = GGML_BLOCKS[ggml_type]
    if n_elements % block_elems:
        raise ValueError(
            f"tensor {name}: {n_elements} elements not a multiple of {type_name} block {block_elems}")
    return (n_elements // block_elems) * block_bytes


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def build_index(path: str) -> TensorIndex:
    """Parse the header and build the tensor index for a GGUF file."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        data = fh.read(min(file_size, 64 * 1024 * 1024))
    reader = _Reader(data)
    if reader.take(4) != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file (bad magic)")
    version = reader.unpack("<I")
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    tensor_count = reader.unpack("<Q")
    kv_count = reader.unpack("<Q")
    if tensor_count > 1 << 20 or kv_count > 1 << 20:
        raise ValueError("GGUF counts implausible")

    metadata: Dict[str, object] = {}
    for _ in range(kv_count):
        key = reader.string()
        metadata[key] = reader.value(reader.unpack("<I"))

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
        raise ValueError(f"general.alignment must be a positive power of two, got {alignment!r}")

    raw: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        name = reader.string()
        n_dims = reader.unpack("<I")
        if n_dims == 0 or n_dims > 8:
            raise ValueError(f"tensor {name}: {n_dims} dims")
        dims = tuple(reader.unpack("<Q") for _ in range(n_dims))
        ggml_type = reader.unpack("<I")
        rel_offset = reader.unpack("<Q")
        raw.append((name, dims, ggml_type, rel_offset))

    data_start = _align_up(reader.pos, alignment)
    entries: List[TensorEntry] = []
    for name, dims, ggml_type, rel_offset in raw:
        n_elements = 1
        for d in dims:
            n_elements *= d
        nbytes = _tensor_nbytes(ggml_type, n_elements, name)
        entries.append(TensorEntry(
            name=name, dims=dims, ggml_type=ggml_type, rel_offset=rel_offset,
            abs_offset=data_start + rel_offset, nbytes=nbytes))
    return TensorIndex(path=path, file_size=file_size, alignment=alignment,
                       data_start=data_start, entries=tuple(entries))


def verify(index: TensorIndex) -> List[str]:
    """Return every alignment, bounds, overlap and uniqueness issue. Empty list means valid."""
    issues: List[str] = []
    seen: Dict[str, int] = {}
    for e in index.entries:
        if e.name in seen:
            issues.append(f"duplicate tensor name {e.name!r}")
        seen[e.name] = 1
        if e.abs_offset % index.alignment:
            issues.append(
                f"{e.name}: absolute offset {e.abs_offset} not aligned to {index.alignment}")
        if e.end > index.file_size:
            issues.append(
                f"{e.name}: range [{e.abs_offset}, {e.end}) exceeds file size {index.file_size}")
        if e.abs_offset < index.data_start:
            issues.append(f"{e.name}: offset {e.abs_offset} precedes data section {index.data_start}")

    ordered = sorted(index.entries, key=lambda e: e.abs_offset)
    for prev, cur in zip(ordered, ordered[1:]):
        if cur.abs_offset < prev.end:
            issues.append(f"{prev.name} and {cur.name} overlap")
    return issues


# ---- Synthetic GGUF writer, used only by the self-test ----------------------

def _w_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(path: str, kvs: List[bytes], tensors: List[Tuple[str, Tuple[int, ...], int, int]],
                data_bytes: int, alignment: int = DEFAULT_ALIGNMENT) -> None:
    """tensors: (name, dims, ggml_type, rel_offset). Writes header, pads to alignment, then data_bytes of zeros."""
    head = bytearray(b"GGUF" + struct.pack("<I", 3))
    head += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    for kv in kvs:
        head += kv
    for name, dims, gtype, rel in tensors:
        head += _w_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            head += struct.pack("<Q", d)
        head += struct.pack("<I", gtype) + struct.pack("<Q", rel)
    # Pad header to the file's alignment so the data section begins there.
    pad = _align_up(len(head), alignment) - len(head)
    with open(path, "wb") as fh:
        fh.write(bytes(head) + b"\x00" * pad + b"\x00" * data_bytes)


def _kv_alignment(value: int) -> bytes:
    return _w_str("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_arch() -> bytes:
    return _w_str("general.architecture") + struct.pack("<I", _T_STRING) + _w_str("llama")


def _self_test() -> List[str]:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    tmp = tempfile.mkdtemp(prefix="tensor_index_")

    # 1. Valid file: three tensors packed at 32-byte aligned relative offsets.
    # F32 x 64 = 256 B at rel 0; Q8_0 x 64 = 68 B at rel 256; F16 x 32 = 64 B at rel 352 (352 % 32 == 0).
    good = os.path.join(tmp, "good.gguf")
    _write_gguf(good, [_kv_arch()],
                [("a.weight", (64,), 0, 0),
                 ("b.weight", (64,), 8, 256),
                 ("c.weight", (32,), 1, 352)],
                data_bytes=352 + 64)
    idx = build_index(good)
    check(verify(idx) == [], f"valid file reported issues: {verify(idx)}")
    check(idx.alignment == DEFAULT_ALIGNMENT, "default alignment wrong")
    check(idx.get("a.weight").nbytes == 256, "F32 nbytes wrong")
    check(idx.get("b.weight").nbytes == 68, "Q8_0 nbytes wrong")
    check(idx.get("c.weight").nbytes == 64, "F16 nbytes wrong")
    check(idx.get("b.weight").abs_offset == idx.data_start + 256, "abs offset wrong")
    check(idx.names() == ["a.weight", "b.weight", "c.weight"], "names wrong")
    try:
        idx.get("missing")
        failures.append("missing lookup should raise KeyError")
    except KeyError:
        pass

    # 2. Misaligned relative offset is reported.
    mis = os.path.join(tmp, "misaligned.gguf")
    _write_gguf(mis, [_kv_arch()],
                [("x.weight", (64,), 0, 0), ("y.weight", (32,), 1, 260)],
                data_bytes=400)
    issues = verify(build_index(mis))
    check(any("y.weight" in i and "not aligned" in i for i in issues),
          f"misalignment not reported: {issues}")

    # 3. Range past end of file is reported.
    oob = os.path.join(tmp, "oob.gguf")
    _write_gguf(oob, [_kv_arch()], [("z.weight", (1024,), 0, 0)], data_bytes=16)
    issues = verify(build_index(oob))
    check(any("exceeds file size" in i for i in issues), f"bounds not reported: {issues}")

    # 4. Overlapping ranges and duplicate names are reported.
    dup = os.path.join(tmp, "dup.gguf")
    _write_gguf(dup, [_kv_arch()],
                [("same", (64,), 0, 0), ("same", (64,), 0, 0)],
                data_bytes=512)
    issues = verify(build_index(dup))
    check(any("duplicate tensor name" in i for i in issues), f"duplicate not reported: {issues}")
    check(any("overlap" in i for i in issues), f"overlap not reported: {issues}")

    # 5. Custom general.alignment is honoured for the data section start.
    al = os.path.join(tmp, "align64.gguf")
    _write_gguf(al, [_kv_arch(), _kv_alignment(64)],
                [("w.weight", (64,), 0, 0)], data_bytes=256, alignment=64)
    idx_al = build_index(al)
    check(idx_al.alignment == 64, "custom alignment not read")
    check(idx_al.data_start % 64 == 0, "data start not aligned to 64")
    check(verify(idx_al) == [], f"align64 file reported issues: {verify(idx_al)}")

    # 6. Invalid alignment, bad magic and unsupported type raise.
    bad_al = os.path.join(tmp, "badalign.gguf")
    _write_gguf(bad_al, [_kv_arch(), _kv_alignment(48)], [], data_bytes=0)
    try:
        build_index(bad_al)
        failures.append("non-power-of-two alignment should raise")
    except ValueError:
        pass
    magic = os.path.join(tmp, "magic.gguf")
    with open(magic, "wb") as fh:
        fh.write(b"NOPE" + b"\x00" * 64)
    try:
        build_index(magic)
        failures.append("bad magic should raise")
    except ValueError:
        pass
    badtype = os.path.join(tmp, "badtype.gguf")
    _write_gguf(badtype, [_kv_arch()], [("q.weight", (256,), 16, 0)], data_bytes=256)
    try:
        build_index(badtype)
        failures.append("unsupported ggml type should raise")
    except ValueError:
        pass

    return failures


def main(argv=None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 6 groups passed")
    print("TENSOR_INDEX_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
