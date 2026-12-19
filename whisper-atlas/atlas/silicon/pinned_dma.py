"""Pinned host staging pool for H2D and D2H copies through the NVRTC CUDA bridge."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

if sys.path and sys.path[0].replace("\\", "/").endswith("silicon"):
    sys.path.pop(0)

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from atlas.silicon.nvrtc_driver import get_driver


class PinnedError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _sym(cuda, name: str):
    for candidate in (name + "_v2", name):
        fn = getattr(cuda, candidate, None)
        if fn is not None:
            return fn
    raise PinnedError("symbol", name)


def _bind(cuda) -> None:
    if getattr(cuda, "_atlas_pinned_bound", False):
        return
    vp = ctypes.c_void_p
    sz = ctypes.c_size_t
    i = ctypes.c_int
    u = ctypes.c_uint
    cuda.atlas_mem_host = _sym(cuda, "cuMemHostAlloc")
    cuda.atlas_mem_host.argtypes = [ctypes.POINTER(vp), sz, u]
    cuda.atlas_mem_host.restype = i
    cuda.atlas_mem_free = _sym(cuda, "cuMemFreeHost")
    cuda.atlas_mem_free.argtypes = [vp]
    cuda.atlas_mem_free.restype = i
    cuda.atlas_stream_create = _sym(cuda, "cuStreamCreate")
    cuda.atlas_stream_create.argtypes = [ctypes.POINTER(vp), u]
    cuda.atlas_stream_create.restype = i
    cuda.atlas_stream_sync = _sym(cuda, "cuStreamSynchronize")
    cuda.atlas_stream_sync.argtypes = [vp]
    cuda.atlas_stream_sync.restype = i
    cuda.atlas_stream_destroy = _sym(cuda, "cuStreamDestroy")
    cuda.atlas_stream_destroy.argtypes = [vp]
    cuda.atlas_stream_destroy.restype = i
    cuda.atlas_h2d = _sym(cuda, "cuMemcpyHtoDAsync")
    cuda.atlas_h2d.argtypes = [ctypes.c_uint64, vp, sz, vp]
    cuda.atlas_h2d.restype = i
    cuda.atlas_d2h = _sym(cuda, "cuMemcpyDtoHAsync")
    cuda.atlas_d2h.argtypes = [vp, ctypes.c_uint64, sz, vp]
    cuda.atlas_d2h.restype = i
    cuda.atlas_ctx_set = _sym(cuda, "cuCtxSetCurrent")
    cuda.atlas_ctx_set.argtypes = [vp]
    cuda.atlas_ctx_set.restype = i
    cuda.atlas_device_get = _sym(cuda, "cuDeviceGet")
    cuda.atlas_device_get.argtypes = [ctypes.POINTER(ctypes.c_int), i]
    cuda.atlas_device_get.restype = i
    cuda.atlas_primary = _sym(cuda, "cuDevicePrimaryCtxRetain")
    cuda.atlas_primary.argtypes = [ctypes.POINTER(vp), ctypes.c_int]
    cuda.atlas_primary.restype = i
    cuda._atlas_pinned_bound = True


class PinnedSlot:
    def __init__(self, pool: "PinnedPool", ptr: int, nbytes: int):
        self.pool = pool
        self.ptr = ptr
        self.nbytes = nbytes
        self.checked_out = True

    def write(self, data: bytes) -> None:
        if len(data) > self.nbytes:
            raise PinnedError("size", "write is larger than the slot")
        ctypes.memmove(self.ptr, data, len(data))

    def read(self, n: int | None = None) -> bytes:
        count = self.nbytes if n is None else n
        if count > self.nbytes:
            raise PinnedError("size", "read is larger than the slot")
        return ctypes.string_at(self.ptr, count)

    def release(self) -> None:
        self.pool.release(self)


class PinnedPool:
    def __init__(self, slots: int, nbytes: int, device: int = 0):
        if slots < 1 or nbytes < 1:
            raise PinnedError("malformed", "slots and nbytes must be positive")
        self.nbytes = nbytes
        self.device = device
        self.driver = get_driver()
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=f"cuda:{device}")
        _bind(self.driver.cuda)
        self._ensure_context()
        self._free: list[int] = []
        self._live: set[int] = set()
        for _i in range(slots):
            ptr = ctypes.c_void_p()
            self.driver._check_cuda(
                self.driver.cuda.atlas_mem_host(ctypes.byref(ptr), nbytes, 1),
                "cuMemHostAlloc",
            )
            self._free.append(ptr.value)
            self._live.add(ptr.value)
        stream = ctypes.c_void_p()
        self.driver._check_cuda(self.driver.cuda.atlas_stream_create(ctypes.byref(stream), 0), "cuStreamCreate")
        self._stream = stream.value
        self.closed = False

    def _ensure_context(self) -> None:
        cuda = self.driver.cuda
        device = ctypes.c_int()
        self.driver._check_cuda(cuda.atlas_device_get(ctypes.byref(device), self.device), "cuDeviceGet")
        context = ctypes.c_void_p()
        self.driver._check_cuda(cuda.atlas_primary(ctypes.byref(context), device), "cuDevicePrimaryCtxRetain")
        self.driver._check_cuda(cuda.atlas_ctx_set(context), "cuCtxSetCurrent")

    def checkout(self) -> PinnedSlot:
        if self.closed:
            raise PinnedError("closed", "pool is closed")
        if not self._free:
            raise PinnedError("busy", "no free pinned slots")
        return PinnedSlot(self, self._free.pop(), self.nbytes)

    def release(self, slot: PinnedSlot) -> None:
        if slot.ptr not in self._live:
            raise PinnedError("foreign", "slot is not from this pool")
        if not slot.checked_out:
            raise PinnedError("double", "slot was already released")
        slot.checked_out = False
        self._free.append(slot.ptr)

    def h2d(self, slot: PinnedSlot, device_ptr: int, nbytes: int) -> None:
        self._copy(slot, nbytes)
        self.driver._check_cuda(
            self.driver.cuda.atlas_h2d(device_ptr, ctypes.c_void_p(slot.ptr), nbytes, ctypes.c_void_p(self._stream)),
            "cuMemcpyHtoDAsync",
        )
        self.sync()

    def d2h(self, device_ptr: int, slot: PinnedSlot, nbytes: int) -> None:
        self._copy(slot, nbytes)
        self.driver._check_cuda(
            self.driver.cuda.atlas_d2h(ctypes.c_void_p(slot.ptr), device_ptr, nbytes, ctypes.c_void_p(self._stream)),
            "cuMemcpyDtoHAsync",
        )
        self.sync()

    def _copy(self, slot: PinnedSlot, nbytes: int) -> None:
        if not slot.checked_out or slot.ptr not in self._live:
            raise PinnedError("slot", "slot is not checked out")
        if nbytes < 1 or nbytes > slot.nbytes:
            raise PinnedError("size", "copy length is outside the slot")

    def sync(self) -> None:
        self.driver._check_cuda(
            self.driver.cuda.atlas_stream_sync(ctypes.c_void_p(self._stream)),
            "cuStreamSynchronize",
        )

    def close(self) -> None:
        if self.closed:
            return
        if len(self._free) != len(self._live):
            raise PinnedError("leak", "checked-out slots are still live")
        cuda = self.driver.cuda
        for ptr in self._free:
            self.driver._check_cuda(cuda.atlas_mem_free(ctypes.c_void_p(ptr)), "cuMemFreeHost")
        self.driver._check_cuda(cuda.atlas_stream_destroy(ctypes.c_void_p(self._stream)), "cuStreamDestroy")
        self._free.clear()
        self._live.clear()
        self.closed = True


def main() -> None:
    pool = PinnedPool(slots=2, nbytes=64)
    try:
        slot = pool.checkout()
        payload = bytes((i * 3) & 255 for i in range(64))
        slot.write(payload)
        device = torch.empty(64, dtype=torch.uint8, device="cuda")
        pool.h2d(slot, device.data_ptr(), 64)
        back = pool.checkout()
        pool.d2h(device.data_ptr(), back, 64)
        if back.read() != payload:
            raise SystemExit("device round-trip mismatch")
        if not torch.equal(device.cpu(), torch.tensor(list(payload), dtype=torch.uint8)):
            raise SystemExit("device tensor mismatch")
        slot.release()
        back.release()
    finally:
        pool.close()
    print("slots=2 bytes=64 roundtrip=1")
    print("SILICON-003_OK")
    print("PASS")


if __name__ == "__main__":
    main()
