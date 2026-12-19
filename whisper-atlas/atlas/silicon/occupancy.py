"""GPU capability probe and warp/SM occupancy auto-tuner.

Uses the NVRTC CUDA driver bridge. Block size is chosen from live device
limits, not a hardcoded GPU table.
"""
from __future__ import annotations

import ctypes

from atlas.silicon.nvrtc_driver import NvrtcError, get_driver

WARP_SIZE_ATTR = 10
MAX_THREADS_PER_BLOCK_ATTR = 1
SM_COUNT_ATTR = 16
MAX_THREADS_PER_SM_ATTR = 39
REGS_PER_SM_ATTR = 82
SMEM_PER_SM_ATTR = 81
CC_MAJOR_ATTR = 75
CC_MINOR_ATTR = 76


class OccupancyError(NvrtcError):
    pass


def _attribute(cuda, device: int, attr: int) -> int:
    cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuda.cuDeviceGet.restype = ctypes.c_int
    cuda.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    cuda.cuDeviceGetAttribute.restype = ctypes.c_int
    handle = ctypes.c_int()
    rc = cuda.cuDeviceGet(ctypes.byref(handle), device)
    if rc != 0:
        raise OccupancyError(f"cuDeviceGet failed: {rc}")
    value = ctypes.c_int()
    rc = cuda.cuDeviceGetAttribute(ctypes.byref(value), attr, handle)
    if rc != 0:
        raise OccupancyError(f"cuDeviceGetAttribute {attr} failed: {rc}")
    return int(value.value)


def device_capability(device: int = 0) -> dict[str, int]:
    driver = get_driver()
    cuda = driver.cuda
    major = _attribute(cuda, device, CC_MAJOR_ATTR)
    minor = _attribute(cuda, device, CC_MINOR_ATTR)
    return {
        "device": device,
        "major": major,
        "minor": minor,
        "warp_size": _attribute(cuda, device, WARP_SIZE_ATTR),
        "max_threads_per_block": _attribute(cuda, device, MAX_THREADS_PER_BLOCK_ATTR),
        "sm_count": _attribute(cuda, device, SM_COUNT_ATTR),
        "max_threads_per_sm": _attribute(cuda, device, MAX_THREADS_PER_SM_ATTR),
        "regs_per_sm": _attribute(cuda, device, REGS_PER_SM_ATTR),
        "smem_per_sm": _attribute(cuda, device, SMEM_PER_SM_ATTR),
    }


def occupancy(cap: dict[str, int], block_size: int, *, regs_per_thread: int = 32, smem_per_block: int = 0) -> float:
    warp = cap["warp_size"]
    if block_size < warp or block_size % warp != 0:
        raise OccupancyError(f"block size {block_size} is not a multiple of warp {warp}")
    if block_size > cap["max_threads_per_block"]:
        raise OccupancyError(f"block size {block_size} exceeds max threads per block")
    warps_per_block = block_size // warp
    max_warps = cap["max_threads_per_sm"] // warp
    by_threads = max_warps // warps_per_block
    by_regs = cap["regs_per_sm"] // (regs_per_thread * block_size) if regs_per_thread else by_threads
    by_smem = cap["smem_per_sm"] // smem_per_block if smem_per_block else by_threads
    blocks = max(0, min(by_threads, by_regs, by_smem))
    active = blocks * warps_per_block
    if max_warps <= 0:
        raise OccupancyError("device reports no warps per SM")
    return active / max_warps


def tune_block_size(cap: dict[str, int], *, regs_per_thread: int = 32, smem_per_block: int = 0) -> dict[str, float | int]:
    best_size = 0
    best_occ = -1.0
    warp = cap["warp_size"]
    limit = cap["max_threads_per_block"]
    size = warp
    while size <= limit:
        score = occupancy(cap, size, regs_per_thread=regs_per_thread, smem_per_block=smem_per_block)
        if score > best_occ:
            best_occ = score
            best_size = size
        size *= 2
    if best_size == 0:
        raise OccupancyError("no legal block size")
    return {"block_size": best_size, "occupancy": best_occ, "sm_count": cap["sm_count"]}
