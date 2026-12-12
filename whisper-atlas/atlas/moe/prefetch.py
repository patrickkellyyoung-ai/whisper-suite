"""Owned pinned snapshots and secondary-stream DMA for next-layer experts."""
from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch


@dataclass
class _Transfer:
    host: dict[str, torch.Tensor]
    gpu: dict[str, torch.Tensor]
    event: torch.cuda.Event
    nbytes: int


class ExpertPrefetcher:
    """Queue hot L+1 experts while L computes, then wait only on their DMA event.

    Inputs are snapshotted into owned pinned memory, so caller mutation after
    prefetch cannot race a transfer. Returned GPU weights are shared read-only
    by convention. Explicit release/close owns cleanup; consumer-stream recording
    protects GPU storage when release happens before consumer kernels finish.
    """

    def __init__(self, device: str = "cuda:0", max_pending_bytes: int = 64 * 1024 * 1024):
        if (isinstance(max_pending_bytes, bool) or not isinstance(max_pending_bytes, int)
                or max_pending_bytes < 1):
            raise ValueError("max_pending_bytes must be a positive integer")
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("expert DMA prefetch requires an available CUDA device")
        index = self.device.index
        if index is None:
            index = torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f"unavailable CUDA device {index}")
        self.device = torch.device("cuda", index)
        self.stream = torch.cuda.Stream(device=self.device)
        self.max_pending_bytes = max_pending_bytes
        self._transfers: dict[tuple[int, int], _Transfer] = {}
        self._pending_bytes = 0
        self._closed = False
        self._lock = threading.RLock()

    @staticmethod
    def _key(layer: int, expert: int) -> tuple[int, int]:
        for name, value in (("layer", layer), ("expert", expert)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        return layer, expert

    def prefetch(self, layer: int, expert: int, weights: Mapping[str, torch.Tensor]) -> bool:
        """Queue one immutable expert snapshot. False means this key is already queued."""
        key = self._key(layer, expert)
        tensors = dict(weights)
        if not tensors:
            raise ValueError("expert weights cannot be empty")
        for name, tensor in tensors.items():
            if not isinstance(name, str) or not name:
                raise ValueError("weight names must be non-empty strings")
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                raise ValueError("expert source weights must be CPU tensors")
            if tensor.layout != torch.strided or tensor.numel() == 0:
                raise ValueError("expert source weights must be non-empty strided tensors")
        size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
        with self._lock:
            if self._closed:
                raise RuntimeError("expert prefetcher is closed")
            if key in self._transfers:
                return False
            if self._pending_bytes + size > self.max_pending_bytes:
                raise MemoryError("pending expert payload exceeds prefetch byte budget")
            host = {
                name: tensor.detach().contiguous().clone().pin_memory()
                for name, tensor in tensors.items()
            }
            try:
                with torch.cuda.stream(self.stream):
                    gpu = {name: tensor.to(self.device, non_blocking=True) for name, tensor in host.items()}
                    event = torch.cuda.Event()
                    event.record(self.stream)
            except RuntimeError:
                self.stream.synchronize()
                raise
            self._transfers[key] = _Transfer(host, gpu, event, size)
            self._pending_bytes += size
            return True

    def get(self, layer: int, expert: int) -> dict[str, torch.Tensor]:
        key = self._key(layer, expert)
        with self._lock:
            if self._closed:
                raise RuntimeError("expert prefetcher is closed")
            if key not in self._transfers:
                raise KeyError(f"expert {key} was not prefetched")
            transfer = self._transfers[key]
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(transfer.event)
            for tensor in transfer.gpu.values():
                tensor.record_stream(consumer)
            return dict(transfer.gpu)

    def release_layer(self, layer: int) -> None:
        self._key(layer, 0)
        with self._lock:
            keys = [key for key in self._transfers if key[0] == layer]
            for key in keys:
                transfer = self._transfers[key]
                transfer.event.synchronize()
                self._pending_bytes -= transfer.nbytes
                del self._transfers[key]

    def stats(self) -> dict:
        with self._lock:
            return {"pending_experts": len(self._transfers), "pending_gpu_payload_bytes": self._pending_bytes,
                    "owned_pinned_bytes": self._pending_bytes, "device": str(self.device),
                    "closed": self._closed}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.stream.synchronize()
            self._transfers.clear()
            self._pending_bytes = 0
            self._closed = True

    def __enter__(self) -> "ExpertPrefetcher":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def main() -> int:
    import unittest

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parents[2] / "tests"), pattern="test_moe_prefetch.py",
    ))
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-371 PASS: secondary-stream expert DMA, owned snapshots and consumer-stream safety verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
