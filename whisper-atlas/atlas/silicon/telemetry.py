"""Pull-based token telemetry with monotonic timings and live CUDA memory.

TTFT begins on the first pull, including lazy producer construction. Decode
rate excludes the first token and consumer pauses; stream rate includes those
pauses. CUDA synchronization and memory sampling are instrumented producer
time. VRAM usage is device-wide, not attributed to one model; the peak is the
maximum observed at token boundaries, not a reset of shared allocator stats.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.pop(0)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ctypes
import numbers
import time
from collections.abc import Callable, Iterator


class CudaMemoryProbe:
    def __init__(self, device: int):
        import torch
        from atlas.silicon.nvrtc_driver import get_driver

        if type(device) is not int or not 0 <= device < torch.cuda.device_count():
            raise ValueError("CUDA device index is unavailable")
        self.device = device
        self.driver = get_driver()
        self._mem_info = self.driver.cuda.cuMemGetInfo_v2
        self._mem_info.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self._mem_info.restype = ctypes.c_int

    def sample(self) -> dict[str, int]:
        import torch

        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            free, total = ctypes.c_size_t(), ctypes.c_size_t()
            self.driver._check_cuda(self._mem_info(ctypes.byref(free), ctypes.byref(total)),
                                    "cuMemGetInfo")
            return {
                "device": self.device,
                "free_bytes": free.value,
                "total_bytes": total.value,
                "used_bytes": total.value - free.value,
                "torch_allocated_bytes": torch.cuda.memory_allocated(self.device),
                "torch_reserved_bytes": torch.cuda.memory_reserved(self.device),
            }


class TelemetryStream(Iterator[int]):
    """Wrap a real lazy token producer; retain counters, not token history.

    Use as a context manager when consumption might stop early. Producer and
    CUDA errors propagate unchanged and leave status='failed'. CPU mode has
    no fabricated VRAM values. This is a single-consumer iterator.
    """

    def __init__(self, producer: Callable[[], Iterator[int]], *, device: int | None = None):
        if not callable(producer):
            raise TypeError("producer must be a callable returning a token iterator")
        self._producer = producer
        self._probe = None if device is None else CudaMemoryProbe(device)
        self._iterator: Iterator[int] | None = None
        self._status = "pending"
        self._tokens = 0
        self._start_ns: int | None = None
        self._first_ns: int | None = None
        self._last_ns: int | None = None
        self._finished_ns: int | None = None
        self._producer_ns = 0
        self._decode_ns = 0
        self._memory: dict[str, int] | None = None
        self._peak_used: int | None = None

    def __next__(self) -> int:
        if self._status in {"completed", "cancelled", "failed"}:
            raise StopIteration
        began = time.perf_counter_ns()
        if self._start_ns is None:
            self._start_ns = began
        try:
            if self._iterator is None:
                self._iterator = iter(self._producer())
            try:
                token = next(self._iterator)
            except StopIteration:
                self._status = "completed"
                self._finished_ns = time.perf_counter_ns()
                self._iterator = None
                raise
            if isinstance(token, bool) or not isinstance(token, numbers.Integral) or token < 0:
                raise ValueError("producer must yield nonnegative integer token IDs")
            if self._probe is not None:
                self._memory = self._probe.sample()
                used = self._memory["used_bytes"]
                self._peak_used = used if self._peak_used is None else max(self._peak_used, used)
            ready = time.perf_counter_ns()
            elapsed = ready - began
            self._producer_ns += elapsed
            if self._tokens:
                self._decode_ns += elapsed
            else:
                self._first_ns = ready
            self._tokens += 1
            self._last_ns = ready
            self._status = "streaming"
            return int(token)
        except StopIteration as exc:
            if self._status == "completed":
                raise
            self._status = "failed"
            self._finished_ns = time.perf_counter_ns()
            raise RuntimeError("unexpected StopIteration outside token iteration") from exc
        except BaseException:
            self._status = "failed"
            self._finished_ns = time.perf_counter_ns()
            raise

    def snapshot(self) -> dict:
        end = self._finished_ns if self._finished_ns is not None else self._last_ns
        stream_ns = (
            self._last_ns - self._first_ns
            if self._first_ns is not None and self._last_ns is not None else 0
        )
        return {
            "status": self._status,
            "completion_tokens": self._tokens,
            "ttft_ms": (
                (self._first_ns - self._start_ns) / 1e6
                if self._first_ns is not None and self._start_ns is not None else None
            ),
            "decode_tokens_per_second": (
                (self._tokens - 1) * 1e9 / self._decode_ns
                if self._tokens > 1 and self._decode_ns else None
            ),
            "stream_tokens_per_second": (
                (self._tokens - 1) * 1e9 / stream_ns if self._tokens > 1 and stream_ns else None
            ),
            "elapsed_ms": (
                (end - self._start_ns) / 1e6
                if end is not None and self._start_ns is not None else None
            ),
            "producer_elapsed_ms": self._producer_ns / 1e6,
            "memory": None if self._memory is None else dict(self._memory),
            "peak_sampled_vram_used_bytes": self._peak_used,
        }

    def close(self) -> None:
        iterator, self._iterator = self._iterator, None
        try:
            closer = getattr(iterator, "close", None)
            if closer is not None:
                closer()
        except BaseException:
            self._status = "failed"
            self._finished_ns = time.perf_counter_ns()
            raise
        if self._status in {"pending", "streaming"}:
            self._status = "cancelled"
            self._finished_ns = time.perf_counter_ns()

    def __enter__(self) -> TelemetryStream:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def main() -> int:
    import pytest
    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "silicon" /
                           "test_silicon_101_telemetry.py"), "-q"])
    if code == 0:
        print("SILICON-101 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
