"""Per-model GGUF metadata inspector: quant, architecture, context, VRAM estimate (APEX2-072-R2).

Reads a GGUF file's header, key/value metadata and tensor table directly from
disk. Tensor data is never loaded; only the offsets the header already gives.

Public API:
  inspect_gguf(path) -> GGUFInfo
      arch, context_length, block_count, embedding_length, head_count,
      head_count_kv, dominant_quant, quant_histogram, weight_bytes,
      kv_cache_bytes_at_ctx, vram_estimate_bytes

Byte formulas (per ggml block layout):
  weight_bytes   = sum over tensors of (n_elements / block_elems) * block_bytes
  kv_cache_bytes = 2 (K and V) * n_layers * ctx * n_kv_heads * head_dim * 2 (f16)
  vram_estimate  = weight_bytes + kv_cache_bytes
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# gguf value types
_SCALAR_FMT = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
    6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}
_T_STRING, _T_ARRAY = 8, 9

# ggml tensor type id -> (name, block_elems, block_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}


class GGUFError(Exception):
    """Raised for files that are not valid GGUF or use an unknown layout."""


@dataclass
class GGUFInfo:
    path: str
    version: int
    arch: Optional[str]
    context_length: Optional[int]
    block_count: Optional[int]
    embedding_length: Optional[int]
    head_count: Optional[int]
    head_count_kv: Optional[int]
    dominant_quant: Optional[str]
    quant_histogram: Dict[str, int] = field(default_factory=dict)
    weight_bytes: int = 0
    kv_cache_bytes_at_ctx: Optional[int] = None
    vram_estimate_bytes: Optional[int] = None


class _Reader:
    def __init__(self, fh):
        self._fh = fh

    def read(self, n: int) -> bytes:
        data = self._fh.read(n)
        if len(data) != n:
            raise GGUFError("unexpected end of file")
        return data

    def unpack(self, fmt: str, size: int):
        return struct.unpack(fmt, self.read(size))[0]

    def string(self) -> str:
        n = self.unpack("<Q", 8)
        if n > 1 << 20:
            raise GGUFError(f"implausible string length {n}")
        return self.read(n).decode("utf-8", errors="strict")

    def value(self, vtype: int):
        if vtype in _SCALAR_FMT:
            fmt, size = _SCALAR_FMT[vtype]
            return self.unpack(fmt, size)
        if vtype == _T_STRING:
            return self.string()
        if vtype == _T_ARRAY:
            etype = self.unpack("<I", 4)
            count = self.unpack("<Q", 8)
            if count > 1 << 24:
                raise GGUFError(f"implausible array length {count}")
            if etype == _T_ARRAY:
                raise GGUFError("nested arrays are not used by GGUF metadata")
            return [self.value(etype) for _ in range(count)]
        raise GGUFError(f"unknown metadata value type {vtype}")


def _block_bytes(type_id: int, n_elements: int) -> int:
    if type_id not in GGML_TYPES:
        raise GGUFError(f"unknown ggml tensor type {type_id}")
    _name, block_elems, block_bytes = GGML_TYPES[type_id]
    if n_elements % block_elems != 0:
        raise GGUFError(
            f"tensor element count {n_elements} is not a multiple of block size {block_elems}"
        )
    return (n_elements // block_elems) * block_bytes


def inspect_gguf(path: str) -> GGUFInfo:
    p = Path(path)
    if not p.is_file():
        raise GGUFError(f"not a file: {path}")
    with p.open("rb") as fh:
        r = _Reader(fh)
        if r.read(4) != GGUF_MAGIC:
            raise GGUFError("missing GGUF magic")
        version = r.unpack("<I", 4)
        if version not in SUPPORTED_VERSIONS:
            raise GGUFError(f"unsupported GGUF version {version}")
        n_tensors = r.unpack("<Q", 8)
        n_kv = r.unpack("<Q", 8)
        meta: Dict[str, object] = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.unpack("<I", 4)
            meta[key] = r.value(vtype)

        histogram: Dict[str, int] = {}
        weight_bytes = 0
        for _ in range(n_tensors):
            r.string()  # tensor name (not needed for sizing)
            n_dims = r.unpack("<I", 4)
            if n_dims == 0 or n_dims > 8:
                raise GGUFError(f"invalid tensor rank {n_dims}")
            dims = [r.unpack("<Q", 8) for _ in range(n_dims)]
            type_id = r.unpack("<I", 4)
            r.unpack("<Q", 8)  # data offset, not needed
            n_elements = 1
            for d in dims:
                n_elements *= d
            if type_id not in GGML_TYPES:
                raise GGUFError(f"unknown ggml tensor type {type_id}")
            qname = GGML_TYPES[type_id][0]
            histogram[qname] = histogram.get(qname, 0) + n_elements
            weight_bytes += _block_bytes(type_id, n_elements)

    arch = meta.get("general.architecture")
    arch = arch if isinstance(arch, str) else None

    def _meta_int(suffix: str) -> Optional[int]:
        if arch is None:
            return None
        v = meta.get(f"{arch}.{suffix}")
        return int(v) if isinstance(v, int) and not isinstance(v, bool) else None

    ctx = _meta_int("context_length")
    n_layers = _meta_int("block_count")
    emb = _meta_int("embedding_length")
    heads = _meta_int("attention.head_count")
    kv_heads = _meta_int("attention.head_count_kv") or heads

    dominant = max(histogram.items(), key=lambda kv: (kv[1], kv[0]))[0] if histogram else None

    kv_bytes: Optional[int] = None
    if ctx and n_layers and emb and heads and kv_heads:
        head_dim = emb // heads
        kv_bytes = 2 * n_layers * ctx * kv_heads * head_dim * 2

    return GGUFInfo(
        path=str(p),
        version=version,
        arch=arch,
        context_length=ctx,
        block_count=n_layers,
        embedding_length=emb,
        head_count=heads,
        head_count_kv=kv_heads,
        dominant_quant=dominant,
        quant_histogram=dict(sorted(histogram.items())),
        weight_bytes=weight_bytes,
        kv_cache_bytes_at_ctx=kv_bytes,
        vram_estimate_bytes=(weight_bytes + kv_bytes) if kv_bytes is not None else None,
    )


def _self_check_file(directory: Path) -> Path:
    """Write a minimal valid GGUF file (one Q4_K and one F16 tensor) for self-checking."""
    def s(text: str) -> bytes:
        raw = text.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    kvs = [
        s("general.architecture") + struct.pack("<I", 8) + s("llama"),
        s("llama.context_length") + struct.pack("<I", 10) + struct.pack("<Q", 2048),
        s("llama.block_count") + struct.pack("<I", 4) + struct.pack("<I", 2),
        s("llama.embedding_length") + struct.pack("<I", 4) + struct.pack("<I", 256),
        s("llama.attention.head_count") + struct.pack("<I", 4) + struct.pack("<I", 8),
    ]
    tensors = [
        s("blk.0.attn_q.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 256, 256)
        + struct.pack("<I", 12) + struct.pack("<Q", 0),
        s("token_embd.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 32, 32)
        + struct.pack("<I", 1) + struct.pack("<Q", 0),
    ]
    blob = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    blob += b"".join(kvs) + b"".join(tensors)
    path = directory / "selfcheck.gguf"
    path.write_bytes(blob)
    return path


def main() -> int:
    import sys
    import tempfile

    if len(sys.argv) == 2:
        info = inspect_gguf(sys.argv[1])
        print(f"arch={info.arch} quant={info.dominant_quant} ctx={info.context_length}")
        return 0
    if len(sys.argv) > 2:
        print("usage: gguf_inspector.py [file.gguf]")
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        info = inspect_gguf(str(_self_check_file(Path(tmp))))
    # Q4_K: 65536 elems -> 256 blocks * 144 = 36864 bytes; F16: 1024 elems -> 2048 bytes.
    assert info.arch == "llama" and info.context_length == 2048
    assert info.dominant_quant == "Q4_K"
    assert info.weight_bytes == 36864 + 2048, info.weight_bytes
    # KV: 2 (K,V) * 2 layers * 2048 ctx * 8 kv heads (no separate kv key) * 32 head_dim (256/8) * 2 bytes
    assert info.kv_cache_bytes_at_ctx == 2 * 2 * 2048 * 8 * 32 * 2, info.kv_cache_bytes_at_ctx
    print("gguf_inspector self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
