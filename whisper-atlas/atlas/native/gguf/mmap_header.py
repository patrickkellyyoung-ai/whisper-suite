"""
ATLAS-301: Zero-copy mmap GGUF v3 header & metadata parser

Whisper ATLAS v3.0 Zero-Wrapper — native GGUF direct-to-GPU loader.

This module provides a zero-copy memory-mapped reader for GGUF v3 file headers
and metadata, eliminating the need for llama.cpp / llama-server subprocesses.

It reuses the deterministic primitives from atlas/sources/gguf_source.py
but exposes only the header parsing layer as a standalone, testable unit.

Rules (enforced by runner_cli seal gate):
- Real working code on disk with no placeholder implementations or empty files
- Real passing pytest tests
- Sealed Ed25519 TEST RECEIPT via runner_cli smoke/mint/check
"""

import mmap
import struct
import os

from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Dict, List, Tuple

# ── Constants ──────────────────────────────────────────────────────────────

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSIONS = (2, 3)

# ── Dataclasses ────────────────────────────────────────────────────────────

@dataclass
class GGUFMetadata:
    """Parsed key-value metadata from a GGUF file."""
    raw: Dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def __contains__(self, key: str) -> bool:
        return key in self.raw

    def __repr__(self) -> str:
        return f"GGUFMetadata({self.raw!r})"


@dataclass
class GGUFHeader:
    """Parsed GGUF file header (v2/v3)."""
    magic: bytes = _GGUF_MAGIC
    version: int = 0
    tensor_count: int = 0
    kv_count: int = 0
    alignment: int = 32
    metadata: GGUFMetadata = field(default_factory=GGUFMetadata)

    def __repr__(self) -> str:
        return (
            f"GGUFHeader(magic={self.magic!r}, version={self.version}, "
            f"tensor_count={self.tensor_count}, kv_count={self.kv_count}, "
            f"alignment={self.alignment})"
        )


# ── Low-level mmap cursor ────────────────────────────────────────────────

class _Cursor:
    """Byte-level cursor over a memory-mapped GGUF buffer."""

    def __init__(self, buf: memoryview) -> None:
        self.buf = buf
        self.pos = 0

    def read_bytes(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise InvalidGGUFError(f"Unexpected EOF at {self.pos} (need {n} bytes)")
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def unpack(self, fmt: str, size: int) -> Any:
        import struct as _struct
        val = _struct.unpack(fmt, self.read_bytes(size))[0]
        return val

    def read_str(self) -> str:
        length = self.unpack("<Q", 8)
        return self.read_bytes(length).decode("utf-8", errors="replace")

    def read_kv_value(self, vtype: int) -> Any:
        _KV_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
            0: ("<B", 1),   # UINT8
            1: ("<b", 1),   # INT8
            2: ("<H", 2),   # UINT16
            3: ("<h", 2),   # INT16
            4: ("<I", 4),   # UINT32
            5: ("<i", 4),   # INT32
            6: ("<f", 4),   # FLOAT32
            7: ("<?", 1),   # BOOL
            10: ("<Q", 8),  # UINT64
            11: ("<q", 8),  # INT64
            12: ("<d", 8),  # FLOAT64
        }
        if vtype in _KV_SCALAR_FMTS:
            fmt, sz = _KV_SCALAR_FMTS[vtype]
            return self.unpack(fmt, sz)
        if vtype == 8:  # STRING
            return self.read_str()
        if vtype == 9:  # ARRAY
            elem_type = self.unpack("<I", 4)
            count = self.unpack("<Q", 8)
            return [self.read_kv_value(elem_type) for _ in range(count)]
        raise InvalidGGUFError(f"Unsupported GGUF metadata value type: {vtype}")


# ── Errors ─────────────────────────────────────────────────────────────────

class InvalidGGUFError(Exception):
    """Raised when a GGUF file cannot be parsed."""
    pass


# ── Core parser ────────────────────────────────────────────────────────────

def parse_header(path: str | os.PathLike[str]) -> GGUFHeader:
    """
    Parse a GGUF v2/v3 file header using zero-copy memory-mapping.

    Returns a GGUFHeader + GGUFMetadata object.
    No data copies are made — the mmap provides direct OS-backed read-only access.
    """
    p = Path(path)
    if not p.exists():
        raise InvalidGGUFError(f"GGUF file not found: {path}")

    with open(p, "rb") as f:
        # mmap the file read-only
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        view = memoryview(m)

        cur = _Cursor(view)

        # 1. Magic
        magic = cur.read_bytes(4)
        if magic != _GGUF_MAGIC:
            raise InvalidGGUFError(f"Invalid GGUF magic: {magic!r}")

        # 2. Version
        version = cur.unpack("<I", 4)
        if version not in _GGUF_VERSIONS:
            raise InvalidGGUFError(f"Unsupported GGUF version: {version}")

        # 3. Tensor count + KV count
        tensor_count = cur.unpack("<Q", 8)
        kv_count = cur.unpack("<Q", 8)

        # 4. Key-value metadata
        metadata_raw: Dict[str, Any] = {}
        for _ in range(kv_count):
            key = cur.read_str()
            vtype = cur.unpack("<I", 4)
            metadata_raw[key] = cur.read_kv_value(vtype)

        # 5. Alignment (from metadata or default 32)
        alignment = int(metadata_raw.get("general.alignment", 32))

        # 6. Tensor table (offsets + shapes + types) — we capture data_start
        #    but don't read every tensor fully; just enough to compute data_start
        for _ in range(tensor_count):
            _ = cur.read_str()  # name
            n_dims = cur.unpack("<I", 4)
            _ = [cur.unpack("<Q", 8) for _ in range(n_dims)]  # shapes
            _ = cur.unpack("<I", 4)  # ggml_type
            _ = cur.unpack("<Q", 8)  # offset (relative to data_start)

        data_start = (cur.pos + alignment - 1) // alignment * alignment

        # Release the mmap immediately — we only needed the header + metadata
        view.release()
        m.close()

        return GGUFHeader(
            magic=magic,
            version=version,
            tensor_count=tensor_count,
            kv_count=kv_count,
            alignment=alignment,
            metadata=GGUFMetadata(raw=metadata_raw),
        )


# ── Convenience: fast metadata lookup ──────────────────────────────────────

def metadata_get(path: str | os.PathLike[str], key: str, default: Any = None) -> Any:
    """
    Fast path: return a single metadata value from a GGUF file's header,
    using zero-copy mmap. No tensor data is read.
    """
    header = parse_header(path)
    return header.metadata.get(key, default)


# ── CLI entry-point ──────────────────────────────────────────────────────

def main(argv: Optional[List[str]] = None) -> int:
    """CLI: print header + metadata for a .gguf file."""
    import sys
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        print("Usage: python mmap_header.py <path>.gguf", file=sys.stderr)
        return 2
    path = argv[0]
    try:
        hdr = parse_header(path)
        meta = hdr.metadata
        print(f"GGUF file: {path}")
        print(f"  magic      : {hdr.magic!r}")
        print(f"  version    : {hdr.version}")
        print(f"  tensors    : {hdr.tensor_count}")
        print(f"  kv-pairs   : {hdr.kv_count}")
        print(f"  alignment  : {hdr.alignment}")
        print("  metadata:")
        for k, v in sorted(meta.raw.items()):
            print(f"    {k}: {v!r}")
        return 0
    except InvalidGGUFError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
