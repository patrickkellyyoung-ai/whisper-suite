"""Read model metadata without loading tensor payloads."""

from __future__ import annotations

import json
import struct
import tracemalloc
from pathlib import Path

_GGUF_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 12: "Q3_K", 13: "Q4_K",
    14: "Q5_K", 15: "Q6_K", 16: "Q8_K", 30: "BF16",
}
_VALUE_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class InspectError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class _Cursor:
    def __init__(self, handle):
        self.handle = handle
        self.read_bytes = 0

    def take(self, n: int) -> bytes:
        blob = self.handle.read(n)
        if len(blob) != n:
            raise InspectError("truncated", f"needed {n} bytes, got {len(blob)}")
        self.read_bytes += n
        return blob

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > 1_000_000:
            raise InspectError("malformed", "string length too large")
        return self.take(n).decode("utf-8")


def _read_value(cur: _Cursor, vtype: int):
    if vtype == 8:
        return cur.string()
    if vtype == 9:
        elem = cur.u32()
        count = cur.u64()
        if count > 100_000:
            raise InspectError("malformed", "array too large for metadata")
        return [_read_value(cur, elem) for _ in range(count)]
    width = _VALUE_WIDTH.get(vtype)
    if width is None:
        raise InspectError("malformed", f"unknown gguf type {vtype}")
    raw = cur.take(width)
    if vtype in (0, 2, 4):
        return int.from_bytes(raw, "little", signed=False)
    if vtype in (1, 3, 5, 11):
        return int.from_bytes(raw, "little", signed=True)
    if vtype == 10:
        return int.from_bytes(raw, "little", signed=False)
    if vtype == 7:
        return raw[0] != 0
    if vtype == 6:
        return struct.unpack("<f", raw)[0]
    return struct.unpack("<d", raw)[0]


def _inspect_gguf(path: Path) -> dict:
    with path.open("rb") as handle:
        cur = _Cursor(handle)
        magic = cur.take(4)
        if magic != b"GGUF":
            raise InspectError("malformed", "not a GGUF file")
        version = cur.u32()
        tensor_count = cur.u64()
        meta_count = cur.u64()
        if tensor_count > 1_000_000 or meta_count > 100_000:
            raise InspectError("malformed", "unreasonable header counts")
        meta = {}
        for _ in range(meta_count):
            key = cur.string()
            vtype = cur.u32()
            meta[key] = _read_value(cur, vtype)
        dtypes = []
        for _ in range(tensor_count):
            cur.string()
            n_dims = cur.u32()
            if n_dims > 8:
                raise InspectError("malformed", "tensor rank too high")
            for _dim in range(n_dims):
                cur.u64()
            dtype = cur.u32()
            cur.u64()
            dtypes.append(_GGUF_TYPES.get(dtype, f"TYPE_{dtype}"))
        header_bytes = cur.read_bytes
    arch = str(meta.get("general.architecture") or "")
    def pick(*keys):
        for key in keys:
            if key in meta:
                return meta[key]
        return None
    return {
        "format": "GGUF",
        "version": version,
        "arch": arch,
        "layers": pick(f"{arch}.block_count"),
        "d_model": pick(f"{arch}.embedding_length"),
        "heads": pick(f"{arch}.attention.head_count"),
        "tensor_count": tensor_count,
        "dtypes": sorted(set(dtypes)),
        "byte_size": path.stat().st_size,
        "header_bytes_read": header_bytes,
    }


def _inspect_safetensors(path: Path) -> dict:
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) < 8:
            raise InspectError("malformed", "short safetensors file")
        (length,) = struct.unpack("<Q", raw_len)
        if length == 0 or length > 8 * 1024 * 1024:
            raise InspectError("malformed", "safetensors header length")
        header = handle.read(length)
        if len(header) != length:
            raise InspectError("truncated", "safetensors header truncated")
    parsed = json.loads(header.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise InspectError("malformed", "safetensors header is not an object")
    dtypes = []
    tensors = 0
    for key, value in parsed.items():
        if key == "__metadata__" or not isinstance(value, dict):
            continue
        tensors += 1
        if "dtype" in value:
            dtypes.append(str(value["dtype"]))
    meta = parsed.get("__metadata__") or {}
    return {
        "format": "SAFETENSORS",
        "version": None,
        "arch": meta.get("architecture") or meta.get("arch"),
        "layers": meta.get("layers") or meta.get("block_count"),
        "d_model": meta.get("d_model") or meta.get("hidden_size"),
        "heads": meta.get("heads") or meta.get("num_attention_heads"),
        "tensor_count": tensors,
        "dtypes": sorted(set(dtypes)),
        "byte_size": path.stat().st_size,
        "header_bytes_read": 8 + length,
    }


def inspect_model(path: str | Path) -> dict:
    file_path = Path(path)
    if not file_path.is_file():
        raise InspectError("missing", f"not a file: {file_path}")
    with file_path.open("rb") as handle:
        magic = handle.read(4)
    if magic == b"GGUF":
        return _inspect_gguf(file_path)
    return _inspect_safetensors(file_path)


def main() -> None:
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    tracemalloc.start()
    info = inspect_model(fixture)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if info["arch"] != "llama":
        raise SystemExit(f"arch {info['arch']}")
    if info["layers"] != 2 or info["d_model"] != 64 or info["heads"] != 4:
        raise SystemExit(f"shape {info}")
    if info["tensor_count"] != 21:
        raise SystemExit(f"tensors {info['tensor_count']}")
    if "F32" not in info["dtypes"]:
        raise SystemExit(f"dtypes {info['dtypes']}")
    if info["header_bytes_read"] >= info["byte_size"]:
        raise SystemExit("inspector read the payload")
    if peak >= 10 * 1024 * 1024:
        raise SystemExit(f"peak memory {peak}")
    print(
        f"arch={info['arch']} layers={info['layers']} d_model={info['d_model']} "
        f"heads={info['heads']} tensors={info['tensor_count']} "
        f"header_bytes={info['header_bytes_read']} file_bytes={info['byte_size']} peak={peak}"
    )
    print("ATLAS-030_OK")
    print("PASS")


if __name__ == "__main__":
    main()
