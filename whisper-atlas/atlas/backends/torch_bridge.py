"""ATLAS-128: zero-copy mmap -> PyTorch tensor bridge.

Opens each tensor shard once as a read-only ``mmap`` and creates PyTorch CPU
tensors directly over that memory with ``torch.frombuffer`` — no disk copies,
no intermediate bytes objects, no extra files. Tensor views share the mmap's
memory: values are bit-for-bit the bytes on disk, and writes through a view
fail because the mapping is read-only.

Works with any ``TensorSource`` whose ``TensorInfo`` entries carry
``shard_path``/``offset``/``shape``/``dtype`` (the safetensors and GGUF
sources used by the ATLAS-120/121 golden tests). Offset bases: a source's
``data_start`` attribute (single-shard safetensors/GGUF) or its per-tensor
absolute offsets (sharded safetensors ``_by_name``) are honored when present.

Lifetime: keep the ``MmapBridge`` open while its tensors are in use; closing
it closes the mmaps and invalidates outstanding views.
"""
from __future__ import annotations

import mmap
from pathlib import Path
from typing import Any

from atlas.interfaces import TensorInfo, TensorSource

_DTYPES = {
    "F32": "float32", "F16": "float16", "BF16": "bfloat16",
    "I8": "int8", "U8": "uint8", "I32": "int32", "I64": "int64",
    "F64": "float64", "BOOL": "bool",
}


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("atlas.backends.torch_bridge requires PyTorch") from exc
    return torch


class MmapBridge:
    """Owns one read-only mmap per shard; mints zero-copy tensor views over them."""

    def __init__(self):
        self._mmaps: dict[str, mmap.mmap] = {}
        self._files: dict[str, Any] = {}

    def _mmap_for(self, shard_path: str | Path) -> mmap.mmap:
        key = str(Path(shard_path))
        if key not in self._mmaps:
            fh = open(key, "rb")
            self._files[key] = fh
            self._mmaps[key] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mmaps[key]

    def __enter__(self) -> "MmapBridge":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for fh in self._files.values():
            fh.close()
        self._mmaps.clear()
        self._files.clear()

    def _absolute_offset(self, source: TensorSource, info: TensorInfo) -> int:
        by_name = getattr(source, "_by_name", None)
        if isinstance(by_name, dict) and info.name in by_name:
            return int(by_name[info.name][1])  # absolute offset in its shard file
        data_start = getattr(source, "data_start", 0)
        return int(data_start or 0) + int(info.offset)

    def tensor(self, source: TensorSource, info: TensorInfo):
        """Zero-copy torch view of one tensor over its shard's mmap."""
        torch = _torch()
        dtype_name = _DTYPES.get(info.dtype)
        if dtype_name is None:
            raise ValueError(f"unsupported tensor dtype {info.dtype!r} for {info.name}")
        dtype = getattr(torch, dtype_name)
        count = 1
        for d in info.shape:
            count *= int(d)
        mm = self._mmap_for(info.shard_path)
        offset = self._absolute_offset(source, info)
        view = torch.frombuffer(mm, dtype=dtype, count=count, offset=offset)
        return view.view(tuple(int(d) for d in info.shape))

    def tensors(self, source: TensorSource) -> dict[str, Any]:
        """Zero-copy views for every tensor in a source, keyed by tensor name."""
        return {t.name: self.tensor(source, t) for t in source.list_tensors()}

    def open_shards(self) -> list[str]:
        return sorted(self._mmaps)


def mmap_tensor(path: str | Path, offset: int, shape: tuple[int, ...], dtype: str):
    """One-shot helper: mmap a single file and return a zero-copy tensor view.

    The caller owns the returned tensor only while keeping a reference to the
    underlying buffer alive through the tensor itself (torch.frombuffer keeps
    the mmap object reachable via the tensor's storage in CPython today, but
    prefer ``MmapBridge`` when lifetime matters).
    """
    torch = _torch()
    dtype_name = _DTYPES.get(dtype)
    if dtype_name is None:
        raise ValueError(f"unsupported tensor dtype {dtype!r}")
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    count = 1
    for d in shape:
        count *= int(d)
    return torch.frombuffer(mm, dtype=getattr(torch, dtype_name),
                            count=count, offset=int(offset)).view(tuple(shape))
