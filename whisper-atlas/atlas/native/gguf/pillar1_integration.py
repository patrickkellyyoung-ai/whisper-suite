"""Pillar 1 integration smoke: load real GGUF tensors directly onto the GPU.

Reads a real GGUF v3 model file in place (header and selected tensor bytes only, never the
whole multi-gigabyte file), uploads a real quantized tensor's raw bytes to a WebGPU storage
buffer, reads them back and checks they are byte-identical, then runs the fused Q6_K MatVec
kernel (wgsl_q6k_matvec) on that real tensor and compares the GPU result with the CPU
reference.

Deliverable: whisper_atlas/atlas/native/gguf/pillar1_integration.py
"""
from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# ggml tensor types used here: (bytes per block, elements per block)
TYPE_F32 = 0
TYPE_F16 = 1
TYPE_Q8_0 = 8
TYPE_Q4_K = 12
TYPE_Q6_K = 14
TYPE_BF16 = 30
TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K", 30: "BF16"}
TYPE_BLOCK = {
    TYPE_F32: (4, 1),
    TYPE_F16: (2, 1),
    TYPE_BF16: (2, 1),
    TYPE_Q8_0: (34, 32),
    TYPE_Q4_K: (144, 256),
    TYPE_Q6_K: (210, 256),
}

# GGUF metadata value types
_KV_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class GgufError(ValueError):
    """The file is not a readable GGUF v3 file."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]  # GGUF order: dims[0] is the innermost (fastest) dimension
    ggml_type: int
    offset: int  # absolute byte offset of the tensor data in the file
    nbytes: int

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.ggml_type, f"type{self.ggml_type}")

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        data = self.fh.read(size)
        if len(data) != size:
            raise GgufError("unexpected end of file")
        return struct.unpack(fmt, data)[0]

    def string(self) -> str:
        n = self.unpack("<Q")
        if n > 1 << 20:
            raise GgufError("string length implausible")
        return self.fh.read(n).decode("utf-8")

    def skip_value(self, vtype: int):
        if vtype in _KV_SCALAR:
            self.fh.read(struct.calcsize(_KV_SCALAR[vtype]))
        elif vtype == 8:
            self.string()
        elif vtype == 9:
            etype = self.unpack("<I")
            count = self.unpack("<Q")
            for _ in range(count):
                self.skip_value(etype)
        else:
            raise GgufError(f"unknown metadata type {vtype}")

    def read_value(self, vtype: int):
        if vtype in _KV_SCALAR:
            return self.unpack(_KV_SCALAR[vtype])
        if vtype == 8:
            return self.string()
        self.skip_value(vtype)
        return None


UNKNOWN_SIZE = -1  # tensor types this loader cannot size; listed, but refused on load


def _tensor_nbytes(ggml_type: int, dims: tuple[int, ...]) -> int:
    if ggml_type not in TYPE_BLOCK:
        return UNKNOWN_SIZE
    block_bytes, block_elems = TYPE_BLOCK[ggml_type]
    n = 1
    for d in dims:
        n *= d
    if n % block_elems:
        raise GgufError(f"element count {n} is not a multiple of block size {block_elems}")
    return (n // block_elems) * block_bytes


def read_header(path: str) -> tuple[dict, list[TensorInfo]]:
    """Parse the GGUF v3 header. Returns (metadata, tensors) without reading tensor data."""
    with open(path, "rb") as fh:
        r = _Reader(fh)
        if fh.read(4) != GGUF_MAGIC:
            raise GgufError("not a GGUF file")
        version = r.unpack("<I")
        if version != 3:
            raise GgufError(f"unsupported GGUF version {version}")
        tensor_count = r.unpack("<Q")
        kv_count = r.unpack("<Q")
        meta = {}
        for _ in range(kv_count):
            key = r.string()
            vtype = r.unpack("<I")
            value = r.read_value(vtype)
            if value is not None:
                meta[key] = value
        infos = []
        for _ in range(tensor_count):
            name = r.string()
            n_dims = r.unpack("<I")
            dims = tuple(r.unpack("<Q") for _ in range(n_dims))
            ggml_type = r.unpack("<I")
            offset = r.unpack("<Q")
            infos.append((name, dims, ggml_type, offset))
        alignment = int(meta.get("general.alignment", DEFAULT_ALIGNMENT))
        data_start = fh.tell()
        if data_start % alignment:
            data_start += alignment - (data_start % alignment)
    tensors = [
        TensorInfo(name, dims, t, data_start + off, _tensor_nbytes(t, dims))
        for name, dims, t, off in infos
    ]
    return meta, tensors


def find_tensor(tensors: list[TensorInfo], ggml_type: int, *, max_bytes: int) -> Optional[TensorInfo]:
    """Smallest tensor of the given type that is at most max_bytes and has rows of 256."""
    cands = [
        t for t in tensors
        if t.ggml_type == ggml_type and 0 < t.nbytes <= max_bytes and len(t.dims) == 2
    ]
    cands = [t for t in cands if t.dims[0] % 256 == 0]
    return min(cands, key=lambda t: t.nbytes) if cands else None


def read_tensor_bytes(path: str, info: TensorInfo) -> bytes:
    if info.nbytes < 0:
        raise GgufError(f"tensor {info.name} has unsupported type {info.type_name}")
    with open(path, "rb") as fh:
        fh.seek(info.offset)
        data = fh.read(info.nbytes)
    if len(data) != info.nbytes:
        raise GgufError(f"tensor {info.name} is truncated on disk")
    return data


DEFAULT_MODEL = r"C:\Users\Kelly\Desktop\Projects\Models\qwen3.5-9b-ud-q4-k-xl.gguf"
SMOKE_ROWS = 64  # rows of the real tensor run through the GPU kernel (CPU reference is slow)


def gpu_roundtrip(raw: bytes) -> tuple[bool, str]:
    """Upload raw tensor bytes to a WebGPU storage buffer and read them back unchanged."""
    import hashlib

    import wgpu

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("no WebGPU adapter available")
    device = adapter.request_device_sync()
    padded = raw + b"\x00" * ((-len(raw)) % 4)
    buf = device.create_buffer_with_data(
        data=padded, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    )
    back = bytes(device.queue.read_buffer(buf))[: len(raw)]
    same = back == raw
    return same, hashlib.sha256(back).hexdigest()


def run_smoke(model_path: str = DEFAULT_MODEL) -> dict:
    """Load a real Q6_K tensor from a real GGUF file, put it on the GPU, and check the kernel."""
    import hashlib

    from wgsl_q6k_matvec import BLOCK_BYTES, Q6KMatVec, matvec_reference

    if not os.path.isfile(model_path):
        raise FileNotFoundError(model_path)
    meta, tensors = read_header(model_path)
    info = find_tensor(tensors, TYPE_Q6_K, max_bytes=8 * 1024 * 1024)
    if info is None:
        raise GgufError("no Q6_K tensor of suitable size in this model")
    raw = read_tensor_bytes(model_path, info)
    file_sha = hashlib.sha256(raw).hexdigest()

    cols, rows_total = info.dims[0], info.dims[1]
    bpr = cols // 256
    rows = min(SMOKE_ROWS, rows_total)
    slice_raw = raw[: rows * bpr * BLOCK_BYTES]

    identical, gpu_sha = gpu_roundtrip(raw)
    if not identical:
        raise AssertionError("GPU round trip altered the tensor bytes")

    rng = np.random.default_rng(1)
    x = rng.standard_normal(cols).astype(np.float32)
    kernel = Q6KMatVec()
    got = kernel.matvec(slice_raw, rows, bpr, x)
    ref = matvec_reference(slice_raw, rows, bpr, x)
    max_err = float(np.max(np.abs(got - ref)))
    if not np.allclose(got, ref, rtol=1e-3, atol=1e-3):
        raise AssertionError(f"GPU kernel mismatch on real tensor, max abs err {max_err}")

    return {
        "model": os.path.basename(model_path),
        "architecture": meta.get("general.architecture"),
        "tensor": info.name,
        "type": info.type_name,
        "dims": info.dims,
        "tensor_bytes": info.nbytes,
        "tensor_sha256": file_sha,
        "gpu_roundtrip_sha256": gpu_sha,
        "rows_checked": rows,
        "max_abs_err": max_err,
        "adapter": kernel.adapter_info.get("device"),
    }


def main() -> int:
    result = run_smoke()
    for k, v in result.items():
        print(f"{k}: {v}")
    assert result["tensor_sha256"] == result["gpu_roundtrip_sha256"]
    print("PILLAR1_INTEGRATION_SMOKE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
