"""Whisper ATLAS v2.0 Pure Silicon — Day-0 Runtime CUDA C++ (.cu) Compiler & Launcher.

Compiles original CUDA C++ (.cu) kernels at runtime via NVIDIA's NVRTC (`nvrtc64_120_0.dll`)
to PTX, caches PTX on disk, and launches kernels directly on NVIDIA GPUs via `nvcuda.dll`
(`cuModuleLoadData` + `cuLaunchKernel`) — ZERO `nvcc`, ZERO Visual Studio, ZERO `llama.cpp`!
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Any

import torch

_cache_override = os.environ.get("ATLAS_PTX_CACHE_DIR")
PTX_CACHE_DIR = (Path(_cache_override).expanduser() if _cache_override
                 else Path.home() / ".atlas" / "ptx_cache")


class NvrtcError(RuntimeError):
    """Raised when NVRTC compilation or CUDA Driver execution fails."""


def _find_nvrtc_dll() -> Path:
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    dlls = sorted(torch_lib.glob("nvrtc64_*.dll"))
    # Prefer the non-".alt" NVRTC DLL: the ".alt" variant looks for a
    # nvrtc-builtins.alt64_*.dll that torch does not ship, so compiling
    # with it fails. The plain nvrtc64_120_0.dll resolves the shipped
    # nvrtc-builtins64_126.dll correctly.
    for cand in dlls:
        if ".alt." not in cand.name:
            return cand
    if dlls:
        return dlls[0]
    raise NvrtcError(f"Could not find nvrtc64_*.dll in {torch_lib}")


class CudaDriverBridge:
    """Thin, verified bridge over NVRTC + CUDA Driver API (`nvcuda.dll`)."""

    def __init__(self) -> None:
        self._nvrtc_path = _find_nvrtc_dll()
        # Ensure torch/lib is on DLL search path so nvrtc-builtins64_124.dll resolves cleanly
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(self._nvrtc_path.parent))
        self.nvrtc = ctypes.CDLL(str(self._nvrtc_path))
        self.cuda = ctypes.WinDLL("nvcuda.dll")
        self._bind_signatures()
        self._check_cuda(self.cuda.cuInit(0), "cuInit")
        self._modules: dict[tuple[int, str], ctypes.c_void_p] = {}
        self._funcs: dict[tuple[int, str, str], ctypes.c_void_p] = {}

    def _bind_signatures(self) -> None:
        c_vp = ctypes.c_void_p
        c_cp = ctypes.c_char_p
        c_i = ctypes.c_int
        c_u = ctypes.c_uint
        c_sz = ctypes.c_size_t

        self.nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(c_vp), c_cp, c_cp, c_i, ctypes.POINTER(c_cp), ctypes.POINTER(c_cp)]
        self.nvrtc.nvrtcCreateProgram.restype = c_i
        self.nvrtc.nvrtcCompileProgram.argtypes = [c_vp, c_i, ctypes.POINTER(c_cp)]
        self.nvrtc.nvrtcCompileProgram.restype = c_i
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.nvrtc.nvrtcGetProgramLogSize.restype = c_i
        self.nvrtc.nvrtcGetProgramLog.argtypes = [c_vp, c_cp]
        self.nvrtc.nvrtcGetProgramLog.restype = c_i
        self.nvrtc.nvrtcGetPTXSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.nvrtc.nvrtcGetPTXSize.restype = c_i
        self.nvrtc.nvrtcGetPTX.argtypes = [c_vp, c_cp]
        self.nvrtc.nvrtcGetPTX.restype = c_i
        self.nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        self.nvrtc.nvrtcDestroyProgram.restype = c_i

        self.cuda.cuInit.argtypes = [c_u]
        self.cuda.cuInit.restype = c_i
        self.cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), c_cp]
        self.cuda.cuModuleLoadData.restype = c_i
        self.cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, c_cp]
        self.cuda.cuModuleGetFunction.restype = c_i
        self.cuda.cuLaunchKernel.argtypes = [
            c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp,
            ctypes.POINTER(c_vp), ctypes.POINTER(c_vp),
        ]
        self.cuda.cuLaunchKernel.restype = c_i

    @staticmethod
    def _check_cuda(rc: int, op: str) -> None:
        if rc != 0:
            raise NvrtcError(f"CUDA Driver error in {op}: code={rc}")

    def compile_to_ptx(self, cu_source: str, *, arch: str | None = None, name: str = "atlas_kernel.cu") -> bytes:
        if arch is None:
            major, minor = torch.cuda.get_device_capability(0)
            arch = f"compute_{major}{minor}"
        cache_key = hashlib.sha256(f"{arch}\n{cu_source}".encode("utf-8")).hexdigest()[:24]
        cache_dir = Path(os.environ.get("ATLAS_PTX_CACHE_DIR", str(PTX_CACHE_DIR))).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{cache_key}.ptx"
        if cache_file.is_file():
            return cache_file.read_bytes()

        prog = ctypes.c_void_p()
        rc = self.nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), cu_source.encode("utf-8"), name.encode("utf-8"), 0, None, None
        )
        if rc != 0:
            raise NvrtcError(f"nvrtcCreateProgram failed: {rc}")
        try:
            opts = (ctypes.c_char_p * 2)(
                f"--gpu-architecture={arch}".encode("utf-8"),
                b"--use_fast_math",
            )
            rc = self.nvrtc.nvrtcCompileProgram(prog, 2, opts)
            if rc != 0:
                log_sz = ctypes.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
                raise NvrtcError(f"NVRTC compile failed ({rc}):\n{log_buf.value.decode('utf-8', 'replace')}")

            ptx_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
            self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
            ptx_bytes = ptx_buf.raw
            cache_file.write_bytes(ptx_bytes)
            return ptx_bytes
        finally:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    def get_function(self, cu_source: str, func_name: str, *, device_idx: int = 0) -> ctypes.c_void_p:
        # Ensure PyTorch's CUDA context is active on target GPU
        torch.cuda.set_device(device_idx)
        _ = torch.empty(1, device=f"cuda:{device_idx}")
        mod_key = hashlib.sha256(cu_source.encode("utf-8")).hexdigest()[:24]
        fkey = (device_idx, mod_key, func_name)
        if fkey in self._funcs:
            return self._funcs[fkey]

        mkey = (device_idx, mod_key)
        if mkey not in self._modules:
            major, minor = torch.cuda.get_device_capability(device_idx)
            ptx = self.compile_to_ptx(cu_source, arch=f"compute_{major}{minor}")
            mod = ctypes.c_void_p()
            self._check_cuda(self.cuda.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")
            self._modules[mkey] = mod

        fn = ctypes.c_void_p()
        self._check_cuda(
            self.cuda.cuModuleGetFunction(ctypes.byref(fn), self._modules[mkey], func_name.encode("utf-8")),
            f"cuModuleGetFunction({func_name})",
        )
        self._funcs[fkey] = fn
        return fn

    def launch(
        self,
        func: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        *,
        shared_mem: int = 0,
        stream_ptr: int = 0,
    ) -> None:
        c_args = []
        ptrs = (ctypes.c_void_p * len(args))()
        for idx, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                val = ctypes.c_uint64(a.data_ptr())
            elif isinstance(a, ctypes._SimpleCData):
                val = a
            elif isinstance(a, int):
                val = ctypes.c_int32(a)
            elif isinstance(a, float):
                val = ctypes.c_float(a)
            else:
                raise TypeError(f"Unsupported kernel arg type: {type(a)}")
            c_args.append(val)
            ptrs[idx] = ctypes.cast(ctypes.byref(val), ctypes.c_void_p)

        self._check_cuda(
            self.cuda.cuLaunchKernel(
                func,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                shared_mem,
                ctypes.c_void_p(stream_ptr),
                ptrs,
                None,
            ),
            "cuLaunchKernel",
        )


_GLOBAL_DRIVER: CudaDriverBridge | None = None


def get_driver() -> CudaDriverBridge:
    global _GLOBAL_DRIVER
    if _GLOBAL_DRIVER is None:
        _GLOBAL_DRIVER = CudaDriverBridge()
    return _GLOBAL_DRIVER
