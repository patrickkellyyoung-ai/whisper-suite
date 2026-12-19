"""Safetensors direct loader with on-load Q8_0 quantisation (ATLAS3-037-R2).

Reads .safetensors files without llama.cpp or a server process:

  * the header (8-byte little-endian length, then JSON) is validated: sizes, dtypes,
    offsets, and tensor byte counts must all agree before any data is touched,
  * tensor data is memory-mapped, so only the requested tensor's bytes are read,
  * ``quantize_q8_0`` converts a tensor to ggml's Q8_0 layout on load: blocks of 32
    values, each a fp16 scale d = absmax/127 followed by 32 int8 codes,
    q = round(x / d), 34 bytes per block,
  * ``upload_q8_0`` moves the packed bytes to a CUDA device through torch when one is
    present; the quantisation itself runs on the host.

Supported dtypes: F32, F16, BF16 (converted to F32 before quantising).
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

MAX_HEADER_BYTES = 100 * 1024 * 1024
Q8_BLOCK = 32
Q8_BLOCK_BYTES = 34  # fp16 scale + 32 int8

_DTYPES = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (None, 2),  # handled by bit-shifting into F32
}


class SafetensorsError(ValueError):
    """Raised for malformed headers, unsupported dtypes, or sizes that do not add up."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    begin: int   # absolute file offset of the first byte
    end: int     # absolute file offset one past the last byte

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


def read_header(path: str) -> Dict[str, TensorInfo]:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise SafetensorsError("file too short for a safetensors header")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen == 0 or hlen > MAX_HEADER_BYTES or 8 + hlen > size:
            raise SafetensorsError(f"header length {hlen} is out of range")
        try:
            meta = json.loads(fh.read(hlen).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SafetensorsError(f"header is not valid JSON: {exc}") from exc
    data_start = 8 + hlen
    if not isinstance(meta, dict):
        raise SafetensorsError("header must be a JSON object")
    meta.pop("__metadata__", None)

    tensors: Dict[str, TensorInfo] = {}
    for name, spec in meta.items():
        if not isinstance(spec, dict):
            raise SafetensorsError(f"tensor {name!r} entry is not an object")
        dtype = spec.get("dtype")
        shape = spec.get("shape")
        offs = spec.get("data_offsets")
        if dtype not in _DTYPES:
            raise SafetensorsError(f"unsupported dtype {dtype!r} for {name!r}")
        if not (isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape)):
            raise SafetensorsError(f"bad shape for {name!r}")
        if not (isinstance(offs, list) and len(offs) == 2 and all(isinstance(o, int) for o in offs)):
            raise SafetensorsError(f"bad data_offsets for {name!r}")
        begin, end = offs
        if begin < 0 or end < begin or data_start + end > size:
            raise SafetensorsError(f"data_offsets for {name!r} fall outside the file")
        numel = 1
        for d in shape:
            numel *= d
        itemsize = _DTYPES[dtype][1]
        if end - begin != numel * itemsize:
            raise SafetensorsError(f"{name!r}: {end - begin} bytes but shape needs {numel * itemsize}")
        tensors[name] = TensorInfo(name, dtype, tuple(shape), data_start + begin, data_start + end)
    return tensors


def _as_f32(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return np.asarray(raw.view("<f4"), dtype=np.float32)
    if dtype == "F16":
        return raw.view("<f2").astype(np.float32)
    if dtype == "BF16":
        as_u32 = raw.view("<u2").astype(np.uint32) << 16
        return as_u32.view(np.float32)
    raise SafetensorsError(f"unsupported dtype {dtype!r}")


def load_tensor_f32(path: str, info: TensorInfo) -> np.ndarray:
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            raw = np.frombuffer(mm, dtype=np.uint8, count=info.end - info.begin, offset=info.begin).copy()
        finally:
            mm.close()
    return _as_f32(raw, info.dtype).reshape(info.shape)


def quantize_q8_0(values: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0: 34-byte blocks of fp16 scale + 32 int8 codes."""
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if flat.size % Q8_BLOCK:
        raise SafetensorsError(f"element count {flat.size} is not a multiple of {Q8_BLOCK}")
    if not np.all(np.isfinite(flat)):
        raise SafetensorsError("tensor contains non-finite values")
    blocks = flat.reshape(-1, Q8_BLOCK)
    amax = np.max(np.abs(blocks), axis=1)
    # Quantise against the fp16 scale that is actually stored, so decode(encode(x)) is consistent.
    d16 = (amax / 127.0).astype("<f2")
    d = d16.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(d > 0, 1.0 / d, 0.0).astype(np.float32)
    q = np.round(blocks * inv[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], Q8_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(packed: bytes, n_elements: int) -> np.ndarray:
    if n_elements % Q8_BLOCK or len(packed) != (n_elements // Q8_BLOCK) * Q8_BLOCK_BYTES:
        raise SafetensorsError("packed Q8_0 size does not match element count")
    arr = np.frombuffer(packed, dtype=np.uint8).reshape(-1, Q8_BLOCK_BYTES)
    d = arr[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1, 1)
    q = arr[:, 2:].copy().view(np.int8).astype(np.float32)
    return (d * q).reshape(-1)


def load_q8_0(path: str, name: str) -> Tuple[bytes, Tuple[int, ...]]:
    """Load one tensor and return (packed Q8_0 bytes, original shape)."""
    tensors = read_header(path)
    if name not in tensors:
        raise SafetensorsError(f"tensor {name!r} not in {os.path.basename(path)}")
    info = tensors[name]
    values = load_tensor_f32(path, info)
    return quantize_q8_0(values), info.shape


def upload_q8_0(packed: bytes, device: Optional[str] = None):
    """Copy packed Q8_0 bytes to a CUDA device as a uint8 tensor."""
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise SafetensorsError("torch is required for device upload") from exc
    if not torch.cuda.is_available():
        raise SafetensorsError("no CUDA device for upload")
    dev = device or "cuda"
    t = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy())
    return t.to(dev)


def main() -> int:
    import tempfile
    tensors = {"w": np.linspace(-1, 1, 64, dtype=np.float32).reshape(2, 32)}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.safetensors")
        _write_safetensors(path, tensors)
        packed, shape = load_q8_0(path, "w")
        restored = dequantize_q8_0(packed, 64).reshape(shape)
        assert shape == (2, 32)
        assert np.max(np.abs(restored - tensors["w"])) <= 1.0 / 127 + 1e-3
    print("safetensors_direct self-check OK")
    return 0


def _write_safetensors(path: str, tensors: Dict[str, np.ndarray]) -> None:
    """Test helper kept here so the self-check can write a real safetensors file."""
    header: Dict[str, dict] = {}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hjson = json.dumps(header).encode("utf-8")
    hjson += b" " * ((8 - len(hjson) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hjson)))
        fh.write(hjson)
        for b in blobs:
            fh.write(b)


if __name__ == "__main__":
    raise SystemExit(main())
