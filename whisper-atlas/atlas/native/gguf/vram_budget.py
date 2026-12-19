"""VRAM budget estimator for arbitrary GGUF files and context lengths.

Pillar 1 of Whisper ATLAS v3.0 Zero-Wrapper: native GGUF loading, no llama.cpp.

The estimator reads only the GGUF header (magic, metadata key/values, tensor
descriptors). It does not load tensor data. From the header it computes:

  weight_bytes  sum over tensors of (n_elements / block_elems) * block_bytes,
                using the ggml block layout for each tensor type.
  kv_bytes      2 (K and V) * n_layers * n_head_kv * head_dim * ctx * bytes_per_elem.

Architecture values come from the metadata keys under the model's
general.architecture prefix (e.g. "qwen2.block_count").
"""
from __future__ import annotations

import os
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# ggml tensor type id -> (bytes per block, elements per block).
# Only types with a fixed, documented block layout are supported. IQ1/IQ2/IQ3
# types are rejected with ValueError rather than estimated with a guess.
GGML_BLOCKS: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    2: ("Q4_0", 18, 32),
    3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32),
    7: ("Q5_1", 24, 32),
    8: ("Q8_0", 34, 32),
    9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256),
    11: ("Q3_K", 110, 256),
    12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256),
    15: ("Q8_K", 292, 256),
    20: ("IQ4_NL", 18, 32),
    23: ("IQ4_XS", 136, 256),
    24: ("I8", 1, 1),
    25: ("I16", 2, 1),
    26: ("I32", 4, 1),
    27: ("I64", 8, 1),
    28: ("F64", 8, 1),
    30: ("BF16", 2, 1),
}

# GGUF metadata value type ids.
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
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size))[0]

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
class TensorDesc:
    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    type_name: str
    n_elements: int
    nbytes: int


@dataclass
class GGUFHeader:
    version: int
    metadata: Dict[str, object]
    tensors: List[TensorDesc] = field(default_factory=list)


@dataclass(frozen=True)
class ModelShape:
    arch: str
    n_layers: int
    n_head_kv: int
    head_dim: int
    ctx_train: Optional[int]


@dataclass(frozen=True)
class VRAMEstimate:
    weight_bytes: int
    kv_bytes: int
    overhead_bytes: int

    @property
    def total_bytes(self) -> int:
        return self.weight_bytes + self.kv_bytes + self.overhead_bytes


def tensor_nbytes(ggml_type: int, n_elements: int) -> int:
    if ggml_type not in GGML_BLOCKS:
        raise ValueError(f"unsupported ggml tensor type {ggml_type}")
    type_name, block_bytes, block_elems = GGML_BLOCKS[ggml_type]
    if n_elements % block_elems:
        raise ValueError(
            f"{type_name}: {n_elements} elements is not a multiple of block size {block_elems}")
    return (n_elements // block_elems) * block_bytes


def read_gguf_header(path: str) -> GGUFHeader:
    """Parse the GGUF header and tensor descriptors. Tensor data is not read."""
    with open(path, "rb") as fh:
        data = fh.read(_header_read_limit(path))
    reader = _Reader(data)
    if reader.take(4) != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file (bad magic)")
    version = reader.unpack("<I")
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    tensor_count = reader.unpack("<Q")
    kv_count = reader.unpack("<Q")
    if kv_count > 1 << 20 or tensor_count > 1 << 20:
        raise ValueError("GGUF counts implausible")

    metadata: Dict[str, object] = {}
    for _ in range(kv_count):
        key = reader.string()
        vtype = reader.unpack("<I")
        metadata[key] = reader.value(vtype)

    tensors: List[TensorDesc] = []
    for _ in range(tensor_count):
        name = reader.string()
        n_dims = reader.unpack("<I")
        if n_dims > 8:
            raise ValueError(f"tensor {name}: {n_dims} dims")
        dims = tuple(reader.unpack("<Q") for _ in range(n_dims))
        ggml_type = reader.unpack("<I")
        reader.unpack("<Q")  # data offset, not needed for sizing
        n_elements = 1
        for d in dims:
            n_elements *= d
        type_name = GGML_BLOCKS.get(ggml_type, ("?",))[0]
        tensors.append(TensorDesc(
            name=name, dims=dims, ggml_type=ggml_type, type_name=type_name,
            n_elements=n_elements, nbytes=tensor_nbytes(ggml_type, n_elements)))
    return GGUFHeader(version=version, metadata=metadata, tensors=tensors)


def _header_read_limit(path: str) -> int:
    # Headers are small; read a bounded prefix but never more than the file.
    return min(os.path.getsize(path), 64 * 1024 * 1024)


def weight_bytes(header: GGUFHeader) -> int:
    return sum(t.nbytes for t in header.tensors)


def model_shape(header: GGUFHeader) -> ModelShape:
    md = header.metadata
    arch = md.get("general.architecture")
    if not isinstance(arch, str):
        raise ValueError("metadata missing general.architecture")

    def need(suffix: str) -> int:
        key = f"{arch}.{suffix}"
        if key not in md:
            raise ValueError(f"metadata missing {key}")
        return int(md[key])

    n_layers = need("block_count")
    n_head = need("attention.head_count")
    n_head_kv_key = f"{arch}.attention.head_count_kv"
    n_head_kv = int(md[n_head_kv_key]) if n_head_kv_key in md else n_head
    key_len_key = f"{arch}.attention.key_length"
    if key_len_key in md:
        head_dim = int(md[key_len_key])
    else:
        embd = need("embedding_length")
        if embd % n_head:
            raise ValueError("embedding_length not divisible by head_count")
        head_dim = embd // n_head
    ctx_key = f"{arch}.context_length"
    ctx_train = int(md[ctx_key]) if ctx_key in md else None
    for label, value in (("block_count", n_layers), ("head_count", n_head),
                         ("head_count_kv", n_head_kv), ("head_dim", head_dim)):
        if value <= 0:
            raise ValueError(f"{label} must be positive, got {value}")
    return ModelShape(arch=arch, n_layers=n_layers, n_head_kv=n_head_kv,
                      head_dim=head_dim, ctx_train=ctx_train)


KV_BYTES_PER_ELEM = {"f16": 2, "bf16": 2, "f32": 4, "q8_0": 1.0625}


def kv_cache_bytes(shape: ModelShape, ctx: int, kv_type: str = "f16") -> int:
    if ctx <= 0:
        raise ValueError("ctx must be positive")
    if kv_type not in KV_BYTES_PER_ELEM:
        raise ValueError(f"unsupported kv cache type {kv_type}")
    per_token_elems = 2 * shape.n_layers * shape.n_head_kv * shape.head_dim
    return int(per_token_elems * ctx * KV_BYTES_PER_ELEM[kv_type])


def estimate(path: str, ctx: int, kv_type: str = "f16",
             overhead_bytes: int = 256 * 1024 * 1024) -> VRAMEstimate:
    header = read_gguf_header(path)
    shape = model_shape(header)
    return VRAMEstimate(
        weight_bytes=weight_bytes(header),
        kv_bytes=kv_cache_bytes(shape, ctx, kv_type),
        overhead_bytes=overhead_bytes,
    )


def fits(est: VRAMEstimate, free_bytes: int, headroom: float = 0.10) -> bool:
    """True when the estimate fits in free VRAM while keeping a headroom fraction free."""
    if not 0.0 <= headroom < 1.0:
        raise ValueError("headroom must be in [0, 1)")
    return est.total_bytes <= free_bytes * (1.0 - headroom)


# ---- Synthetic GGUF writer, used only by the self-test ----------------------

def _w_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _w_kv_u32(key: str, value: int) -> bytes:
    return _w_str(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _w_kv_str(key: str, value: str) -> bytes:
    return _w_str(key) + struct.pack("<I", _T_STRING) + _w_str(value)


def write_synthetic_gguf(path: str, kvs: List[bytes],
                         tensors: List[Tuple[str, Tuple[int, ...], int]]) -> None:
    body = bytearray()
    body += GGUF_MAGIC + struct.pack("<I", 3)
    body += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    for kv in kvs:
        body += kv
    offset = 0
    for name, dims, gtype in tensors:
        body += _w_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            body += struct.pack("<Q", d)
        body += struct.pack("<I", gtype) + struct.pack("<Q", offset)
        offset += 1
    with open(path, "wb") as fh:
        fh.write(bytes(body))


def _llama_like_kvs(n_layers: int, n_head: int, n_head_kv: int, embd: int,
                    ctx_train: int) -> List[bytes]:
    return [
        _w_kv_str("general.architecture", "llama"),
        _w_kv_u32("llama.block_count", n_layers),
        _w_kv_u32("llama.attention.head_count", n_head),
        _w_kv_u32("llama.attention.head_count_kv", n_head_kv),
        _w_kv_u32("llama.embedding_length", embd),
        _w_kv_u32("llama.context_length", ctx_train),
    ]


def _self_test() -> List[str]:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    tmpdir = tempfile.mkdtemp(prefix="vram_budget_")

    # 1. Block-size arithmetic matches ggml layouts.
    check(tensor_nbytes(12, 256) == 144, "Q4_K 256 elems should be 144 bytes")
    check(tensor_nbytes(8, 64) == 68, "Q8_0 64 elems should be 68 bytes")
    check(tensor_nbytes(0, 1000) == 4000, "F32 1000 elems should be 4000 bytes")
    check(tensor_nbytes(14, 512) == 420, "Q6_K 512 elems should be 420 bytes")
    try:
        tensor_nbytes(12, 100)
        failures.append("Q4_K non-multiple should raise")
    except ValueError:
        pass
    try:
        tensor_nbytes(16, 256)  # IQ2_XXS: not in the supported table
        failures.append("unsupported type should raise")
    except ValueError:
        pass

    # 2. Full header round trip with exact weight and KV totals.
    # KV per token: 2 * 2 layers * 2 kv heads * 64 head_dim = 512 elems -> 1024 bytes f16.
    path = os.path.join(tmpdir, "tiny.gguf")
    write_synthetic_gguf(
        path,
        _llama_like_kvs(n_layers=2, n_head=2, n_head_kv=2, embd=128, ctx_train=4096),
        [("token_embd.weight", (1000,), 0),
         ("blk.0.attn_q.weight", (256,), 12),
         ("blk.0.ffn_up.weight", (64,), 8)],
    )
    est = estimate(path, ctx=1024, kv_type="f16", overhead_bytes=0)
    check(est.weight_bytes == 4000 + 144 + 68, f"weight bytes {est.weight_bytes}")
    check(est.kv_bytes == 1024 * 1024, f"kv bytes {est.kv_bytes}")
    check(est.total_bytes == est.weight_bytes + est.kv_bytes, "total mismatch")

    # 3. KV scales linearly with context and with kv dtype width.
    header = read_gguf_header(path)
    shape = model_shape(header)
    check(shape.ctx_train == 4096 and shape.head_dim == 64, "shape fields wrong")
    check(kv_cache_bytes(shape, 2048, "f16") == 2 * kv_cache_bytes(shape, 1024, "f16"),
          "kv not linear in ctx")
    check(kv_cache_bytes(shape, 1024, "f32") == 2 * kv_cache_bytes(shape, 1024, "f16"),
          "f32 kv should be double f16")

    # 4. head_dim falls back to embedding_length / head_count when key_length absent.
    path_gqa = os.path.join(tmpdir, "gqa.gguf")
    write_synthetic_gguf(
        path_gqa,
        _llama_like_kvs(n_layers=4, n_head=8, n_head_kv=2, embd=512, ctx_train=8192),
        [("output.weight", (512, 32), 1)],
    )
    shape_gqa = model_shape(read_gguf_header(path_gqa))
    check(shape_gqa.head_dim == 64, f"fallback head_dim {shape_gqa.head_dim}")
    check(kv_cache_bytes(shape_gqa, 1000, "f16") == 2 * 4 * 2 * 64 * 1000 * 2,
          "GQA kv bytes wrong")

    # 5. fits() respects headroom.
    e = VRAMEstimate(weight_bytes=5_000, kv_bytes=1_000, overhead_bytes=0)
    check(fits(e, free_bytes=7_000, headroom=0.10), "6000 should fit in 7000 with 10% headroom")
    check(not fits(e, free_bytes=6_000, headroom=0.10), "6000 should not fit in 6000 with 10% headroom")

    # 6. Invalid inputs raise.
    bad = os.path.join(tmpdir, "bad.gguf")
    with open(bad, "wb") as fh:
        fh.write(b"NOPE" + b"\x00" * 64)
    try:
        read_gguf_header(bad)
        failures.append("bad magic should raise")
    except ValueError:
        pass
    missing = os.path.join(tmpdir, "nometa.gguf")
    write_synthetic_gguf(missing, [_w_kv_str("general.architecture", "llama")], [])
    try:
        model_shape(read_gguf_header(missing))
        failures.append("missing block_count should raise")
    except ValueError:
        pass
    try:
        kv_cache_bytes(shape, 0, "f16")
        failures.append("ctx=0 should raise")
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
    print("VRAM_BUDGET_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
