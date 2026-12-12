"""CUDA stream synchronization & timing profiler (ATLAS-141).

Measures prefill/decode time with ``torch.cuda.Event(enable_timing=True)`` so the
numbers are real *GPU execution* time on the stream, not the (asynchronous) time
it took the CPU to enqueue the kernels.  Events are recorded without blocking;
the single synchronization happens when a result is read.

On a CPU device (or ``device="auto"`` with no CUDA) it falls back to
``time.perf_counter`` and says so via ``timer.backend == "perf_counter"``; asking
explicitly for a CUDA device that does not exist raises ``BackendFailureError``.
"""
from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import torch

from atlas.errors import BackendFailureError


@dataclass
class Measurement:
    name: str
    backend: str                      # "cuda_event" | "perf_counter"
    launch_wall_ms: float             # CPU time spent inside the region (enqueue time for async GPU work)
    _start: Any = field(repr=False, default=None)
    _end: Any = field(repr=False, default=None)
    _ms: float | None = field(repr=False, default=None)

    @property
    def elapsed_ms(self) -> float:
        """GPU (or wall) milliseconds; synchronizes on the region's end event the first time."""
        if self._ms is None:
            if self.backend == "cuda_event":
                self._end.synchronize()
                self._ms = float(self._start.elapsed_time(self._end))
            else:
                self._ms = self._end - self._start  # perf_counter pair, already in ms
        return self._ms


class CudaTimer:
    def __init__(self, device: str = "auto") -> None:
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            dev = torch.device(device)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(f"invalid device {device!r}") from exc
        if dev.type == "cuda":
            if not torch.cuda.is_available() or (dev.index or 0) >= torch.cuda.device_count():
                raise BackendFailureError(cause=f"CUDA device {device!r} is not available")
            self.backend = "cuda_event"
        elif dev.type == "cpu":
            self.backend = "perf_counter"
        else:
            raise ValueError(f"unsupported device type {dev.type!r}")
        self.device = dev
        self._measurements: list[Measurement] = []

    # -- recording -------------------------------------------------------
    @contextmanager
    def region(self, name: str) -> Iterator[Measurement]:
        """Time everything enqueued on the device's current stream inside the block."""
        t0 = time.perf_counter()
        if self.backend == "cuda_event":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            start.record(stream)
            m = Measurement(name, self.backend, 0.0, start, end)
            try:
                yield m
            finally:
                end.record(stream)  # recorded even if the block raised
                m.launch_wall_ms = (time.perf_counter() - t0) * 1000.0
                self._measurements.append(m)
        else:
            m = Measurement(name, self.backend, 0.0, t0 * 1000.0, None)
            try:
                yield m
            finally:
                t1 = time.perf_counter() * 1000.0
                m._end = t1
                m.launch_wall_ms = t1 - t0 * 1000.0
                self._measurements.append(m)

    def synchronize(self) -> None:
        if self.backend == "cuda_event":
            torch.cuda.synchronize(self.device)

    # -- results ---------------------------------------------------------
    @property
    def measurements(self) -> list[Measurement]:
        return list(self._measurements)

    def elapsed_ms(self, name: str) -> list[float]:
        return [m.elapsed_ms for m in self._measurements if m.name == name]

    def reset(self) -> None:
        self._measurements.clear()


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


class PhaseProfiler:
    """Prefill / decode timing on top of :class:`CudaTimer`."""

    def __init__(self, device: str = "auto") -> None:
        self.timer = CudaTimer(device)
        self._prefill_tokens = 0
        self._decode_tokens = 0

    @contextmanager
    def prefill(self, n_tokens: int) -> Iterator[Measurement]:
        if n_tokens < 1:
            raise ValueError("n_tokens must be >= 1")
        self._prefill_tokens += n_tokens
        with self.timer.region("prefill") as m:
            yield m

    @contextmanager
    def decode_step(self, n_tokens: int = 1) -> Iterator[Measurement]:
        if n_tokens < 1:
            raise ValueError("n_tokens must be >= 1")
        self._decode_tokens += n_tokens
        with self.timer.region("decode") as m:
            yield m

    def report(self) -> dict:
        pre = self.timer.elapsed_ms("prefill")
        dec = sorted(self.timer.elapsed_ms("decode"))
        pre_ms, dec_ms = sum(pre), sum(dec)
        return {
            "backend": self.timer.backend,
            "device": str(self.timer.device),
            "prefill_ms": pre_ms,
            "prefill_tokens": self._prefill_tokens,
            "prefill_tok_per_s": (self._prefill_tokens / (pre_ms / 1000.0)) if pre_ms > 0 else 0.0,
            "decode_steps": len(dec),
            "decode_tokens": self._decode_tokens,
            "decode_ms_total": dec_ms,
            "decode_ms_mean": statistics.fmean(dec) if dec else 0.0,
            "decode_ms_p50": _pct(dec, 0.5),
            "decode_ms_p95": _pct(dec, 0.95),
            "decode_tok_per_s": (self._decode_tokens / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0,
        }


def time_callable(fn: Callable[[], Any], device: str = "auto", warmup: int = 2, iters: int = 5) -> dict:
    """Run ``fn`` ``warmup`` + ``iters`` times and return GPU-ms stats for the timed runs."""
    if iters < 1 or warmup < 0:
        raise ValueError("iters must be >= 1 and warmup >= 0")
    timer = CudaTimer(device)
    for _ in range(warmup):
        fn()
    timer.synchronize()
    for _ in range(iters):
        with timer.region("run"):
            fn()
    ms = sorted(timer.elapsed_ms("run"))
    return {"backend": timer.backend, "iters": iters, "min_ms": ms[0], "median_ms": statistics.median(ms),
            "max_ms": ms[-1], "mean_ms": statistics.fmean(ms)}
