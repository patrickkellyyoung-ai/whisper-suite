"""SILICON-002: multi-GPU CUDA stream pool and async event sync manager.

Built directly on the NVRTC/CUDA Driver bridge in nvrtc_driver.py. No llama.cpp
dependency. Streams and events are created, recorded, waited on, and destroyed
through the Driver API (nvcuda.dll) via the bridge's `cuda` handle.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

from atlas.silicon.nvrtc_driver import CudaDriverBridge, get_driver

CU_STREAM_NON_BLOCKING = 0x1
CU_EVENT_DISABLE_TIMING = 0x2


@dataclass
class _DeviceCtx:
    device_idx: int
    ctx: ctypes.c_void_p
    streams: list = field(default_factory=list)
    events: list = field(default_factory=list)


class StreamPool:
    """Pool of non-blocking CUDA streams per device, with event-based sync.

    Usage:
        pool = StreamPool(device_idx=0, size=4)
        s = pool.acquire()             # stream index
        ev = pool.record(s)            # event after work queued on stream s
        pool.wait(other_stream, ev)    # other stream waits for ev (GPU-side)
        pool.synchronize(s)            # host waits for stream s
        pool.close()
    """

    def __init__(self, device_idx: int = 0, size: int = 4, driver: CudaDriverBridge | None = None):
        if size < 1:
            raise ValueError("size must be >= 1")
        self.driver = driver or get_driver()
        self.device_idx = device_idx
        self.size = size
        self._cuda = self.driver.cuda
        self._check = self.driver._check_cuda
        self._ctx = self._retain_primary_context(device_idx)
        self._streams: list[ctypes.c_void_p] = []
        self._events: list[ctypes.c_void_p] = []
        self._next = 0
        self._closed = False
        for _ in range(size):
            s = ctypes.c_void_p()
            self._check(self._cuda.cuStreamCreate(ctypes.byref(s), CU_STREAM_NON_BLOCKING), "cuStreamCreate")
            self._streams.append(s)

    # ---- context ---------------------------------------------------------
    def _retain_primary_context(self, device_idx: int) -> ctypes.c_void_p:
        dev = ctypes.c_int()
        self._check(self._cuda.cuDeviceGet(ctypes.byref(dev), device_idx), "cuDeviceGet")
        ctx = ctypes.c_void_p()
        self._check(self._cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        self._check(self._cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self._primary_dev = dev
        return ctx

    # ---- stream management -----------------------------------------------
    def acquire(self) -> int:
        """Round-robin stream index. Caller is responsible for ordering."""
        self._require_open()
        idx = self._next
        self._next = (self._next + 1) % self.size
        return idx

    def stream_ptr(self, idx: int) -> int:
        self._require_open()
        return self._streams[idx].value or 0

    # ---- events ----------------------------------------------------------
    def record(self, stream_idx: int) -> int:
        """Record an event on stream `stream_idx`. Returns an event handle index."""
        self._require_open()
        ev = ctypes.c_void_p()
        self._check(self._cuda.cuEventCreate(ctypes.byref(ev), CU_EVENT_DISABLE_TIMING), "cuEventCreate")
        self._check(self._cuda.cuEventRecord(ev, self._streams[stream_idx]), "cuEventRecord")
        self._events.append(ev)
        return len(self._events) - 1

    def wait(self, stream_idx: int, event_idx: int) -> None:
        """GPU-side wait: stream `stream_idx` blocks until event completes. Host does not block."""
        self._require_open()
        self._check(
            self._cuda.cuStreamWaitEvent(self._streams[stream_idx], self._events[event_idx], 0),
            "cuStreamWaitEvent",
        )

    def query_event(self, event_idx: int) -> bool:
        """True if the event has completed. Non-blocking."""
        self._require_open()
        rc = self._cuda.cuEventQuery(self._events[event_idx])
        if rc == 0:
            return True
        if rc == 600:  # CUDA_ERROR_NOT_READY
            return False
        self._check(rc, "cuEventQuery")
        return False

    def synchronize_event(self, event_idx: int) -> None:
        """Host blocks until the event completes."""
        self._require_open()
        self._check(self._cuda.cuEventSynchronize(self._events[event_idx]), "cuEventSynchronize")

    def synchronize(self, stream_idx: int) -> None:
        """Host blocks until all work queued on stream `stream_idx` finishes."""
        self._require_open()
        self._check(self._cuda.cuStreamSynchronize(self._streams[stream_idx]), "cuStreamSynchronize")

    def synchronize_all(self) -> None:
        self._require_open()
        for i in range(self.size):
            self.synchronize(i)

    # ---- lifecycle -------------------------------------------------------
    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("StreamPool is closed")

    def close(self) -> None:
        if self._closed:
            return
        self.synchronize_all()
        for ev in self._events:
            self._check(self._cuda.cuEventDestroy(ev), "cuEventDestroy")
        for s in self._streams:
            self._check(self._cuda.cuStreamDestroy(s), "cuStreamDestroy")
        self._events.clear()
        self._streams.clear()
        self._cuda.cuDevicePrimaryCtxRelease(self._primary_dev)
        self._closed = True

    def __enter__(self) -> "StreamPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class MultiGpuStreams:
    """One StreamPool per visible CUDA device."""

    def __init__(self, device_indices: list[int] | None = None, size_per_device: int = 4):
        if device_indices is None:
            import torch

            device_indices = list(range(torch.cuda.device_count()))
        if not device_indices:
            raise RuntimeError("no CUDA devices available")
        self.pools = {d: StreamPool(device_idx=d, size=size_per_device) for d in device_indices}

    def pool(self, device_idx: int) -> StreamPool:
        return self.pools[device_idx]

    def close(self) -> None:
        for p in self.pools.values():
            p.close()
        self.pools.clear()

    def __enter__(self) -> "MultiGpuStreams":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
