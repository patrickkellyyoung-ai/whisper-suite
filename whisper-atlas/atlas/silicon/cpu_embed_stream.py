"""Row-bounded GGUF embedding reads; only requested rows are staged onto CUDA.

The weight table stays in the source's read-only CPU mmap. F32/F16/BF16/Q8_0
are supported; other formats fail explicitly. CUDA DMA uses the shared NVRTC
driver bridge through PinnedPool, not a model-server backend.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.pop(0)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numbers
import threading
from typing import TYPE_CHECKING, Iterable

import numpy as np

from atlas.silicon.ggml_types import byte_size
from atlas.sources.gguf_source import GgufTensorSource

if TYPE_CHECKING:
    import torch
    from atlas.silicon.pinned_dma import PinnedPool


class EmbeddingError(ValueError):
    pass


class CPUEmbeddingStreamer:
    def __init__(self, source: GgufTensorSource, tensor: str = "token_embd.weight",
                 *, max_batch: int = 128) -> None:
        if type(max_batch) is not int or max_batch < 1:
            raise EmbeddingError("max_batch must be a positive integer")
        info = next((info for info in source.list_tensors() if info.name == tensor), None)
        if info is None:
            raise KeyError(f"embedding tensor not found: {tensor}")
        if len(info.shape) != 2 or any(dimension <= 0 for dimension in info.shape):
            raise EmbeddingError("embedding tensor must have [width, vocabulary] dimensions")
        if info.dtype not in {"F32", "F16", "BF16", "Q8_0"}:
            raise EmbeddingError(f"unsupported embedding format: {info.dtype}")
        self.width, self.vocabulary = info.shape
        self.row_bytes = byte_size(info.dtype, self.width)
        if self.row_bytes * self.vocabulary != info.nbytes:
            raise EmbeddingError("embedding byte count does not match row layout")
        self.source, self.tensor, self.dtype = source, tensor, info.dtype
        self.max_batch = max_batch
        self._owned = False
        self._closed = False
        self._lock = threading.RLock()
        self._pools: dict[int, PinnedPool] = {}

    @classmethod
    def open(cls, path: str | Path, tensor: str = "token_embd.weight",
             *, max_batch: int = 128) -> CPUEmbeddingStreamer:
        source = GgufTensorSource(path, packed_quants=True)
        initialized = False
        try:
            streamer = cls(source, tensor, max_batch=max_batch)
            streamer._owned = True
            initialized = True
            return streamer
        finally:
            if not initialized:
                source.close()

    def _ids(self, tokens: Iterable[int]) -> list[int]:
        if isinstance(tokens, (str, bytes)):
            raise EmbeddingError("tokens must be an iterable of integer IDs")
        ids = []
        for token in tokens:
            if len(ids) >= self.max_batch:
                raise EmbeddingError("token batch exceeds max_batch")
            if isinstance(token, bool) or not isinstance(token, numbers.Integral):
                raise EmbeddingError("token IDs must be integers")
            token = int(token)
            if not 0 <= token < self.vocabulary:
                raise EmbeddingError(f"token ID outside vocabulary: {token}")
            ids.append(token)
        return ids

    def fetch_cpu(self, tokens: Iterable[int]) -> np.ndarray:
        with self._lock:
            if self._closed:
                raise EmbeddingError("embedding streamer is closed")
            ids = self._ids(tokens)
            output = np.empty((len(ids), self.width), dtype=np.float32)
            view = self.source.read_tensor_view(self.tensor)
            try:
                for index, token in enumerate(ids):
                    start = token * self.row_bytes
                    raw = bytes(view[start:start + self.row_bytes])
                    if self.dtype in {"F32", "F16"}:
                        output[index] = np.frombuffer(raw, dtype="<f4" if self.dtype == "F32" else "<f2")
                    elif self.dtype == "BF16":
                        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                        output[index] = bits.view(np.float32)
                    else:
                        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
                        scales = blocks[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
                        values = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
                        output[index] = (values * scales[:, None]).reshape(-1)
            finally:
                view.release()
            return output

    def fetch_cuda(self, tokens: Iterable[int], *, device: int = 0) -> torch.Tensor:
        import torch
        from atlas.silicon.pinned_dma import PinnedPool

        if type(device) is not int or not 0 <= device < torch.cuda.device_count():
            raise EmbeddingError("CUDA device index is unavailable")
        with self._lock:
            rows = self.fetch_cpu(tokens)
            with torch.cuda.device(device):
                output = torch.empty(rows.shape, dtype=torch.float32, device=f"cuda:{device}")
                if not rows.size:
                    return output
                if device not in self._pools:
                    self._pools[device] = PinnedPool(1, self.max_batch * self.width * 4, device=device)
                pool = self._pools[device]
                slot = pool.checkout()
                try:
                    slot.write(rows.tobytes())
                    # Reused allocator memory may still be in use on the caller's stream.
                    torch.cuda.current_stream(device).synchronize()
                    pool.h2d(slot, output.data_ptr(), rows.nbytes)
                finally:
                    slot.release()
            return output

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._pools:
                import torch
                for device, pool in self._pools.items():
                    with torch.cuda.device(device):
                        pool.close()
            self._pools.clear()
            if self._owned:
                self.source.close()
            self._closed = True

    def __enter__(self) -> CPUEmbeddingStreamer:
        if self._closed:
            raise EmbeddingError("embedding streamer is closed")
        return self

    def __exit__(self, *_) -> None:
        self.close()


def main() -> int:
    import pytest
    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "silicon" /
                           "test_silicon_014_cpu_embed_stream.py"), "-q"])
    if code == 0:
        print("SILICON-014 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
