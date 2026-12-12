"""Python `GgufTensorSource` implementing `TensorSource` with zero-copy mmap/atlas_core."""
from __future__ import annotations

import json
import mmap
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.errors import InvalidModelError, UnsupportedDtypeError
from atlas.interfaces import TensorInfo, TensorSource
from atlas.sources.arch_normalize import (  # noqa: F401  (ATLAS-049 re-export)
    ARCH_CONFIG_KEYS,
    diff_arch_configs,
    normalize_gguf_arch,
    normalize_hf_config,
    shared_keys,
)

_GGUF_MAGIC = b"GGUF"

# GGML type -> (name, block_size, type_size_bytes)
_GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    30: ("BF16", 1, 2),
}

# ATLAS-056: real GGML quantization ids this reader recognises by name but does not decode.
_GGML_UNSUPPORTED_NAMES: dict[int, str] = {
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 34: "TQ1_0", 35: "TQ2_0",
}


# ATLAS-305: block layouts of the K-quant / I-quant / ternary types, as (name, elements per block, bytes per block).
# Sizes are the exact ggml `block_*` struct sizes; they are verified against real GGUF files on disk by
# tests/test_gguf_v3_dtypes.py (a wrong size breaks tensor contiguity, which that test checks to the byte).
_PACKED_QUANT_TYPES: dict[int, tuple[str, int, int]] = {
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
}


class GgufUnsupportedDtypeError(UnsupportedDtypeError):
    """UNSUPPORTED_DTYPE naming the exact tensor and dtype (also in `cause` and str())."""

    def __init__(self, path: Any, tensor: str, ggml_type: int) -> None:
        self.tensor = tensor
        self.ggml_type = int(ggml_type)
        self.dtype = _GGML_UNSUPPORTED_NAMES.get(self.ggml_type, f"GGML_TYPE_{self.ggml_type}")
        detail = f"{path}: tensor {tensor!r} has unsupported dtype {self.dtype!r} (GGML type id {self.ggml_type})"
        super().__init__(cause=detail)
        self.message = f"UNSUPPORTED_DTYPE: {detail}"
        self.args = (self.message,)

    def __str__(self) -> str:
        return self.message


_KV_SCALAR_FMTS: dict[int, tuple[str, int]] = {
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


class _Cursor:
    def __init__(self, buf: memoryview) -> None:
        self.buf = buf
        self.pos = 0

    def read_bytes(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise InvalidModelError(f"Unexpected EOF at {self.pos} (need {n} bytes)")
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def unpack(self, fmt: str, size: int) -> Any:
        val = struct.unpack(fmt, self.read_bytes(size))[0]
        return val

    def read_str(self) -> str:
        length = self.unpack("<Q", 8)
        return self.read_bytes(length).decode("utf-8", errors="replace")

    def read_kv_value(self, vtype: int) -> Any:
        if vtype in _KV_SCALAR_FMTS:
            fmt, sz = _KV_SCALAR_FMTS[vtype]
            return self.unpack(fmt, sz)
        if vtype == 8:  # STRING
            return self.read_str()
        if vtype == 9:  # ARRAY
            elem_type = self.unpack("<I", 4)
            count = self.unpack("<Q", 8)
            return [self.read_kv_value(elem_type) for _ in range(count)]
        raise InvalidModelError(f"Unsupported GGUF metadata value type: {vtype}")


def _tensor_nbytes(shape: tuple[int, ...], ggml_type: int) -> int:
    if ggml_type not in _GGML_TYPES:
        raise InvalidModelError(f"Unsupported GGML type id: {ggml_type}")
    _, block_size, type_size = _GGML_TYPES[ggml_type]
    numel = 1
    for dim in shape:
        numel *= dim
    if numel % block_size != 0:
        raise InvalidModelError(f"Tensor numel {numel} not divisible by block_size {block_size}")
    return (numel // block_size) * type_size


class GgufTensorSource(TensorSource):
    """Read-only zero-copy GGUF v2/v3 tensor source backed by OS mmap."""

    def __init__(self, path: str | os.PathLike[str], *, packed_quants: bool = False) -> None:
        """``packed_quants=True`` (ATLAS-305) exposes K-/I-/ternary-quant tensors as packed read-only byte
        views instead of raising UNSUPPORTED_DTYPE at open. Default False keeps the strict ATLAS-056 behaviour."""
        self.packed_quants = bool(packed_quants)
        self.path = Path(path)
        if not self.path.exists():
            raise InvalidModelError(f"GGUF file not found: {self.path}")
        self._fh = open(self.path, "rb")
        if self._fh.seek(0, os.SEEK_END) == 0:
            self._fh.close()
            raise InvalidModelError(f"GGUF file is empty: {self.path}")
        self._fh.seek(0)
        self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._view = memoryview(self._mmap)
        self._metadata: dict[str, Any] = {}
        self._tensors: dict[str, tuple[TensorInfo, int, int]] = {}
        try:
            self._parse()
        except BaseException:
            # A rejected file must not stay mapped/locked (Windows cannot delete it otherwise).
            for closer in (self._view.release, self._mmap.close, self._fh.close):
                try:
                    closer()
                except Exception:  # noqa: BLE001 - best-effort cleanup, original error wins
                    pass
            raise

    def _parse(self) -> None:
        cur = _Cursor(self._view)
        magic = cur.read_bytes(4)
        if magic != _GGUF_MAGIC:
            raise InvalidModelError(f"Invalid GGUF magic: {magic!r}")
        version = cur.unpack("<I", 4)
        if version not in (2, 3):
            raise InvalidModelError(f"Unsupported GGUF version: {version}")
        tensor_count = cur.unpack("<Q", 8)
        kv_count = cur.unpack("<Q", 8)

        for _ in range(kv_count):
            key = cur.read_str()
            vtype = cur.unpack("<I", 4)
            self._metadata[key] = cur.read_kv_value(vtype)

        alignment = int(self._metadata.get("general.alignment", 32))
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            name = cur.read_str()
            n_dims = cur.unpack("<I", 4)
            shape = tuple(cur.unpack("<Q", 8) for _ in range(n_dims))
            ggml_type = cur.unpack("<I", 4)
            offset = cur.unpack("<Q", 8)
            raw_tensors.append((name, shape, ggml_type, offset))

        data_start = (cur.pos + alignment - 1) // alignment * alignment
        for name, shape, ggml_type, rel_offset in raw_tensors:
            if ggml_type in _GGML_TYPES:
                dtype_name = _GGML_TYPES[ggml_type][0]
                nbytes = _tensor_nbytes(shape, ggml_type)
            elif self.packed_quants and ggml_type in _PACKED_QUANT_TYPES:
                dtype_name, block, block_bytes = _PACKED_QUANT_TYPES[ggml_type]
                if not shape or shape[0] % block != 0:  # ggml packs whole blocks along the first (ne0) axis
                    raise InvalidModelError(
                        f"Tensor {name!r} ({dtype_name}) first dim {shape[0] if shape else None} is not a multiple "
                        f"of block size {block}")
                numel = 1
                for dim in shape:
                    numel *= dim
                nbytes = (numel // block) * block_bytes
            else:
                raise GgufUnsupportedDtypeError(self.path, name, ggml_type)
            abs_start = data_start + rel_offset
            abs_end = abs_start + nbytes
            if abs_end > len(self._view):
                raise InvalidModelError(f"Tensor {name!r} out of bounds ({abs_end} > {len(self._view)})")
            info = TensorInfo(
                name=name,
                shape=shape,
                dtype=dtype_name,
                nbytes=nbytes,
                offset=abs_start,
                shard_path=str(self.path),
            )
            self._tensors[name] = (info, abs_start, abs_end)

    def format_name(self) -> str:
        return "gguf"

    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def list_tensors(self) -> list[TensorInfo]:
        return [entry[0] for entry in self._tensors.values()]

    def read_tensor_view(self, name: str) -> memoryview:
        if name not in self._tensors:
            raise KeyError(f"Tensor not found: {name}")
        _, start, end = self._tensors[name]
        return self._view[start:end]

    # -- ATLAS-305: exact byte ranges of packed (quantized) tensors --------
    def tensor_byte_range(self, name: str) -> tuple[int, int]:
        """Absolute ``(start, end)`` byte offsets of ``name`` in the file (end exclusive)."""
        if name not in self._tensors:
            raise KeyError(f"Tensor not found: {name}")
        _, start, end = self._tensors[name]
        return start, end

    def packed_layout(self, name: str) -> dict[str, Any]:
        """Block layout of a tensor: dtype, elements/bytes per block, blocks per row, rows, byte range."""
        info, start, end = self._tensors[name] if name in self._tensors else (None, 0, 0)
        if info is None:
            raise KeyError(f"Tensor not found: {name}")
        table = {**_PACKED_QUANT_TYPES, **_GGML_TYPES}
        entry = next((v for v in table.values() if v[0] == info.dtype), None)
        _, block, block_bytes = entry  # type: ignore[misc]
        row_elems = info.shape[0] if info.shape else 1
        rows = (end - start) // block_bytes * block // row_elems if row_elems else 0
        return {"dtype": info.dtype, "block_size": block, "block_bytes": block_bytes,
                "blocks_per_row": row_elems // block, "rows": rows, "n_blocks": (end - start) // block_bytes,
                "start": start, "end": end, "nbytes": end - start}

    # -- ATLAS-050: Q8 scale extraction & dequantization -------------------
    def q8_scales(self) -> dict[str, float]:
        """Per-tensor scales from the ``atlas.q8_scales_json`` KV (ATLAS-050).

        The golden Q8_0/I8 fixture stores one scale per I8 tensor as a JSON
        string metadata value. Returns {} when the key is absent (plain
        F32/block-Q8_0 files carry their scales inline instead).
        """
        cached = getattr(self, "_q8_scales_cache", None)
        if cached is not None:
            return dict(cached)
        raw = self._metadata.get("atlas.q8_scales_json")
        scales: dict[str, float] = {}
        if raw is not None:
            try:
                parsed = json.loads(raw) if isinstance(raw, str) else raw
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"atlas.q8_scales_json is not valid JSON: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("atlas.q8_scales_json must decode to a JSON object")
            for key, value in parsed.items():
                scales[str(key)] = float(value)
        self._q8_scales_cache = scales
        return dict(scales)

    def tensor_scale(self, name: str) -> float:
        """The per-tensor I8 scale for `name` (explicit KeyError when absent)."""
        scales = self.q8_scales()
        if name not in scales:
            raise KeyError(
                f"no scale for I8 tensor {name!r} in atlas.q8_scales_json "
                f"({len(scales)} scales present)")
        return scales[name]

    def quantization_descriptor(self, name: str) -> dict[str, Any]:
        """Storage descriptor for one tensor (dtype, block layout, scale)."""
        if name not in self._tensors:
            raise KeyError(f"Tensor not found: {name}")
        info, _, _ = self._tensors[name]
        table = {**_PACKED_QUANT_TYPES, **_GGML_TYPES}
        ggml_id = next((tid for tid, (dname, _, _) in table.items()
                        if dname == info.dtype), None)
        block_size = block_bytes = None
        if ggml_id is not None:
            _, block_size, block_bytes = table[ggml_id]
        scale = self.q8_scales().get(name)
        return {
            "tensor": name,
            "dtype": info.dtype,
            "ggml_type": ggml_id,
            "shape": list(info.shape),
            "block_size": block_size,
            "block_bytes": block_bytes,
            "nbytes": info.nbytes,
            "per_tensor_scale": scale,
        }

    def dequantize_tensor(self, name: str):
        """Decode one tensor to a float32 NumPy array (ATLAS-050).

        * F32/F16: straight decode.
        * I8 (type 24): int8 payload scaled by the per-tensor scale from
          ``atlas.q8_scales_json`` (the golden-fixture quantization).
        * Q8_0 (type 8): 34-byte blocks - f16 scale + 32 int8 values.
        Other dtypes raise GgufUnsupportedDtypeError explicitly.
        """
        import numpy as np  # noqa: PLC0415 - lazy: source module stays importable without numpy

        if name not in self._tensors:
            raise KeyError(f"Tensor not found: {name}")
        info, start, end = self._tensors[name]
        raw = bytes(self._view[start:end])
        if info.dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(info.shape).astype(np.float32)
        if info.dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(info.shape).astype(np.float32)
        if info.dtype == "I8":
            scale = self.tensor_scale(name)
            return (np.frombuffer(raw, dtype=np.int8).astype(np.float32) * np.float32(scale)
                    ).reshape(info.shape)
        if info.dtype == "Q8_0":
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            scales = blocks[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
            values = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
            return (values * scales[:, None]).reshape(-1).reshape(info.shape)
        ggml_id = next((tid for tid, (dname, _, _) in {**_PACKED_QUANT_TYPES, **_GGML_TYPES}.items()
                        if dname == info.dtype), -1)
        raise GgufUnsupportedDtypeError(self.path, name, ggml_id)

    def dequantize_all(self) -> dict[str, Any]:
        """Dequantize every tensor in the file to float32 arrays."""
        return {name: self.dequantize_tensor(name) for name in self._tensors}

    def close(self) -> None:
        if self._view is not None:
            self._view.release()
            self._view = None  # type: ignore[assignment]
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None  # type: ignore[assignment]
        if self._fh is not None:
            self._fh.close()
            self._fh = None  # type: ignore[assignment]

    def __enter__(self) -> GgufTensorSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def tokenizer_metadata(self) -> "TokenizerMetadata":
        """Embedded tokenizer metadata of this file (ATLAS-048)."""
        return extract_tokenizer_metadata(self)


# ---------------------------------------------------------------------------
# ATLAS-048: embedded tokenizer metadata extractor
#
# GGUF files can carry their own tokenizer as ordinary metadata keys:
#   tokenizer.ggml.model          str    "llama" (SentencePiece), "gpt2" (BPE), ...
#   tokenizer.ggml.tokens         [str]  the vocabulary, index == token id
#   tokenizer.ggml.scores         [f32]  one score per token (SentencePiece)
#   tokenizer.ggml.merges         [str]  BPE merge rules, "left right"
#   tokenizer.ggml.bos_token_id   int    beginning-of-sequence id
#   tokenizer.ggml.eos_token_id   int    end-of-sequence id
#
# Absence is normal (many GGUFs ship without one; the golden fixtures do), so
# a missing tokenizer is reported as ``present=False``, never raised. A
# tokenizer that IS there but internally inconsistent (scores not matching the
# vocabulary, an id pointing outside it, wrong value types) is a corrupt file
# and raises InvalidModelError rather than handing the engine a vocabulary
# that would silently mis-tokenize.
# ---------------------------------------------------------------------------

TOKENIZER_KEY_MODEL = "tokenizer.ggml.model"
TOKENIZER_KEY_TOKENS = "tokenizer.ggml.tokens"
TOKENIZER_KEY_SCORES = "tokenizer.ggml.scores"
TOKENIZER_KEY_MERGES = "tokenizer.ggml.merges"
TOKENIZER_KEY_BOS = "tokenizer.ggml.bos_token_id"
TOKENIZER_KEY_EOS = "tokenizer.ggml.eos_token_id"


@dataclass(frozen=True)
class TokenizerMetadata:
    """Tokenizer metadata embedded in a GGUF file.

    ``present`` is True when the file carries a vocabulary
    (``tokenizer.ggml.tokens``). Every other field is None when its key is
    absent. Lists are copies: mutating them never touches the source.
    """

    present: bool
    model: Optional[str] = None
    tokens: Optional[list] = None
    scores: Optional[list] = None
    merges: Optional[list] = None
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None

    @property
    def vocab_size(self) -> int:
        return len(self.tokens) if self.tokens is not None else 0

    def to_summary(self) -> dict:
        """Compact JSON-safe view (counts instead of the full arrays)."""
        return {
            "present": self.present,
            "model": self.model,
            "vocab_size": self.vocab_size,
            "has_scores": self.scores is not None,
            "merge_count": len(self.merges) if self.merges is not None else 0,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
        }


def _tok_array(meta: Mapping[str, Any], key: str, kind: type, kind_name: str) -> Optional[list]:
    if key not in meta:
        return None
    value = meta[key]
    if not isinstance(value, list):
        raise InvalidModelError(f"{key} must be an array, got {type(value).__name__}")
    for i, item in enumerate(value):
        ok = isinstance(item, kind) and not isinstance(item, bool)
        if kind is float:
            ok = isinstance(item, (int, float)) and not isinstance(item, bool)
        if not ok:
            raise InvalidModelError(f"{key}[{i}] must be {kind_name}, got {type(item).__name__}")
    return list(value)


def _tok_id(meta: Mapping[str, Any], key: str) -> Optional[int]:
    if key not in meta:
        return None
    value = meta[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidModelError(f"{key} must be an integer id, got {type(value).__name__}")
    if value < 0:
        raise InvalidModelError(f"{key} must be non-negative, got {value}")
    return int(value)


def extract_tokenizer_metadata(source: Any) -> TokenizerMetadata:
    """Extract the embedded tokenizer from a GGUF source, path, or metadata dict.

    ``source`` may be an open ``GgufTensorSource`` (left open), a path (opened
    and closed here), or a plain metadata mapping. Raises InvalidModelError
    for a tokenizer that is present but inconsistent.
    """
    if isinstance(source, GgufTensorSource):
        meta: Mapping[str, Any] = source.metadata()
    elif isinstance(source, Mapping):
        meta = source
    elif isinstance(source, (str, os.PathLike)):
        with GgufTensorSource(source) as opened:
            meta = opened.metadata()
    else:
        raise TypeError("source must be a GgufTensorSource, a path, or a metadata mapping")

    model = meta.get(TOKENIZER_KEY_MODEL)
    if model is not None and not isinstance(model, str):
        raise InvalidModelError(f"{TOKENIZER_KEY_MODEL} must be a string, got {type(model).__name__}")

    tokens = _tok_array(meta, TOKENIZER_KEY_TOKENS, str, "a string")
    if tokens is not None and not tokens:
        raise InvalidModelError(f"{TOKENIZER_KEY_TOKENS} is present but empty")
    scores = _tok_array(meta, TOKENIZER_KEY_SCORES, float, "a number")
    merges = _tok_array(meta, TOKENIZER_KEY_MERGES, str, "a string")
    bos = _tok_id(meta, TOKENIZER_KEY_BOS)
    eos = _tok_id(meta, TOKENIZER_KEY_EOS)

    if tokens is not None:
        if scores is not None and len(scores) != len(tokens):
            raise InvalidModelError(
                f"{TOKENIZER_KEY_SCORES} has {len(scores)} entries but the vocabulary has {len(tokens)}"
            )
        for key, tid in ((TOKENIZER_KEY_BOS, bos), (TOKENIZER_KEY_EOS, eos)):
            if tid is not None and tid >= len(tokens):
                raise InvalidModelError(f"{key}={tid} is outside the vocabulary of {len(tokens)} tokens")

    return TokenizerMetadata(
        present=tokens is not None,
        model=model,
        tokens=tokens,
        scores=scores,
        merges=merges,
        bos_token_id=bos,
        eos_token_id=eos,
    )


def main() -> int:
    fixtures = _ROOT / "fixtures" / "golden_llama_tiny"
    for fname in ("model_f32.gguf", "model_q8_0.gguf"):
        fpath = fixtures / fname
        with GgufTensorSource(fpath) as src:
            assert src.format_name() == "gguf"
            tensors = src.list_tensors()
            assert len(tensors) == 21, f"Expected 21 tensors in {fname}, got {len(tensors)}"
            for t in tensors:
                mv = src.read_tensor_view(t.name)
                assert isinstance(mv, memoryview)
                assert len(mv) == t.nbytes
                mv.release()
    print("GGUF_SOURCE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
