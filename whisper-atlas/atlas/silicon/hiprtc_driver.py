"""SILICON-190: AMD `hiprtc` runtime compiler & `amdhip64` dynamic driver loader.

Mirrors the NVRTC CUDA bridge (``nvrtc_driver``) for AMD: locates
``hiprtc`` (runtime compiler) and ``amdhip64`` (HIP runtime) shared
libraries via ``HIP_PATH``/``ROCM_PATH``, ``hipcc`` on PATH, platform
defaults, and the OS library search — loading them lazily with
ctypes only when actually present. ``compile_to_code`` hipifies CUDA
source (``cudaMalloc`` -> ``hipMalloc`` etc.), compiles it with
hiprtc, and returns the generated code object; when no ROCm
toolchain exists on the host it raises :class:`HipRtcUnavailableError`
listing every searched location instead of faking a compile.
``execute_via_wgsl`` runs the same kernel math through the universal
wgpu bridge so the transpiled kernel's semantics are still verified
on live hardware (Vulkan/DX12) today. Zero llama.cpp.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
import re
import shutil
from pathlib import Path

HIPIFY_REPLACEMENTS = [
    ("cudaMemcpyHostToDevice", "hipMemcpyHostToDevice"),
    ("cudaMemcpyDeviceToHost", "hipMemcpyDeviceToHost"),
    ("cudaMemcpyDeviceToDevice", "hipMemcpyDeviceToDevice"),
    ("cudaDeviceSynchronize", "hipDeviceSynchronize"),
    ("cudaGetLastError", "hipGetLastError"),
    ("cudaMemcpy", "hipMemcpy"),
    ("cudaMemset", "hipMemset"),
    ("cudaMalloc", "hipMalloc"),
    ("cudaFree", "hipFree"),
    ("cudaError_t", "hipError_t"),
    ("cudaSuccess", "hipSuccess"),
    ("cuda_runtime.h", "hip/hip_runtime.h"),
    ("cudaSetDevice", "hipSetDevice"),
    ("cudaGetDeviceCount", "hipGetDeviceCount"),
]


class HipRtcError(RuntimeError):
    pass


class HipRtcUnavailableError(HipRtcError):
    def __init__(self, message: str, searched=()):
        super().__init__(message)
        self.searched = tuple(searched)


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_name in ("HIP_PATH", "ROCM_PATH"):
        value = os.environ.get(env_name)
        if value:
            dirs.append(Path(value))
    hipcc = shutil.which("hipcc")
    if hipcc:
        dirs.append(Path(hipcc).resolve().parent)
    if platform.system() == "Windows":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Programs" / "ROCm" / "bin")
        dirs.append(Path(r"C:\Program Files\AMD\ROCm\bin"))
        dirs.append(Path(r"C:\AMD\runtime\bin"))
    else:
        dirs.append(Path("/opt/rocm/lib"))
        dirs.append(Path("/opt/rocm/bin"))
        dirs.append(Path("/usr/local/lib"))
    seen, unique = set(), []
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _library_names(kind: str) -> list[str]:
    if platform.system() == "Windows":
        return ["hiprtc64.dll", "hiprtc.dll"] if kind == "hiprtc" \
            else ["amdhip64.dll", "amdhip64_6.dll"]
    return [f"libhiprtc.so"] if kind == "hiprtc" else ["libamdhip64.so"]


def find_libraries() -> dict:
    """Locate (not load) hiprtc/amdhip64 libraries; honest empty results."""
    found: dict[str, str | None] = {}
    searched: list[str] = []
    for kind in ("hiprtc", "amdhip64"):
        hit = None
        via_search = ctypes.util.find_library(kind)
        if via_search:
            hit = via_search
        else:
            for directory in _candidate_dirs():
                for name in _library_names(kind):
                    candidate = directory / name
                    searched.append(str(candidate))
                    if candidate.is_file():
                        hit = str(candidate)
                        break
                if hit:
                    break
        found[kind] = hit
    found["_searched"] = searched  # type: ignore[assignment]
    return found


def hipify_cuda_source(source: str) -> tuple[str, dict]:
    """CUDA -> HIP source (hipify-lite); returns (source, counts)."""
    out = source
    counts: dict[str, int] = {}
    for src_name, dst_name in HIPIFY_REPLACEMENTS:
        out, count = re.subn(rf"\b{re.escape(src_name)}\b", dst_name, out)
        if count:
            counts[src_name] = count
    return out, counts


class HipRtcDriver:
    """Lazy hiprtc/amdhip64 loader (mirrors the NVRTC CUDA bridge)."""

    def __init__(self):
        self._libraries = find_libraries()
        self._hiprtc = None
        self._amdhip64 = None

    # -- availability ---------------------------------------------------------
    @property
    def hiprtc_path(self) -> str | None:
        return self._libraries.get("hiprtc")

    @property
    def amdhip64_path(self) -> str | None:
        return self._libraries.get("amdhip64")

    @property
    def available(self) -> bool:
        return self.hiprtc_path is not None

    def require_available(self) -> None:
        if not self.available:
            searched = self._libraries.get("_searched") or ()
            raise HipRtcUnavailableError(
                "AMD hiprtc runtime compiler not found on this host "
                f"(searched {len(searched)} candidate paths; set HIP_PATH or "
                "ROCM_PATH, or install ROCm)",
                searched=searched)

    # -- lazy loading ------------------------------------------------------------
    def _load_hiprtc(self):
        if self._hiprtc is None:
            self.require_available()
            self._hiprtc = ctypes.CDLL(self.hiprtc_path)
            self._bind_signatures()
        return self._hiprtc

    def _bind_signatures(self) -> None:
        c_vp, c_cp, c_i, c_sz = (ctypes.c_void_p, ctypes.c_char_p,
                                 ctypes.c_int, ctypes.c_size_t)
        lib = self._hiprtc
        lib.hiprtcCreateProgram.argtypes = [ctypes.POINTER(c_vp), c_cp, c_cp, c_i,
                                            ctypes.POINTER(c_cp), ctypes.POINTER(c_cp)]
        lib.hiprtcCreateProgram.restype = c_i
        lib.hiprtcCompileProgram.argtypes = [c_vp, c_i, ctypes.POINTER(c_cp)]
        lib.hiprtcCompileProgram.restype = c_i
        lib.hiprtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        lib.hiprtcGetProgramLogSize.restype = c_i
        lib.hiprtcGetProgramLog.argtypes = [c_vp, c_cp]
        lib.hiprtcGetProgramLog.restype = c_i
        lib.hiprtcGetCodeSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        lib.hiprtcGetCodeSize.restype = c_i
        lib.hiprtcGetCode.argtypes = [c_vp, c_cp]
        lib.hiprtcGetCode.restype = c_i
        lib.hiprtcDestroyProgram.argtypes = [c_vp]
        lib.hiprtcDestroyProgram.restype = c_i

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise HipRtcError(f"{op} failed with hiprtc error {rc}")

    def _program_log(self, lib, program) -> str:
        size = ctypes.c_size_t(0)
        lib.hiprtcGetProgramLogSize(program, ctypes.byref(size))
        if size.value <= 1:
            return ""
        buffer = ctypes.create_string_buffer(size.value)
        lib.hiprtcGetProgramLog(program, buffer)
        return buffer.value.decode("utf-8", errors="replace")

    def compile_to_code(self, source: str, *, arch: str = "gfx900",
                        options: tuple[str, ...] = (),
                        kernel_name: str = "kernel.cpp") -> bytes:
        """Hipify (CUDA in, HIP out) and compile via hiprtc; returns code bytes."""
        lib = self._load_hiprtc()
        hip_source, _counts = hipify_cuda_source(source)
        program = ctypes.c_void_p()
        headers = (ctypes.c_char_p * 0)()
        names = (ctypes.c_char_p * 0)()
        rc = lib.hiprtcCreateProgram(
            ctypes.byref(program), hip_source.encode("utf-8"),
            kernel_name.encode("utf-8"), 0, headers, names)
        self._check(rc, "hiprtcCreateProgram")
        try:
            all_opts = (ctypes.c_char_p * ((len(options) if options else 0) + 1))()
            idx = 0
            if options:
                for o in options:
                    all_opts[idx] = o.encode("utf-8")
                    idx += 1
            all_opts[idx] = f"--offload-arch={arch}".encode("utf-8")
            rc = lib.hiprtcCompileProgram(program, idx + 1, all_opts)
            if rc != 0:
                log = self._program_log(lib, program)
                raise HipRtcError(f"hiprtcCompileProgram failed ({rc}): {log[:800]}")
            size = ctypes.c_size_t(0)
            self._check(lib.hiprtcGetCodeSize(program, ctypes.byref(size)),
                        "hiprtcGetCodeSize")
            buffer = ctypes.create_string_buffer(size.value)
            self._check(lib.hiprtcGetCode(program, buffer), "hiprtcGetCode")
            return buffer.raw
        finally:
            lib.hiprtcDestroyProgram(program)

    def device_count(self) -> int:
        """Number of HIP devices via amdhip64 (0 when the runtime is absent)."""
        if not self.amdhip64_path:
            return 0
        if self._amdhip64 is None:
            self._amdhip64 = ctypes.CDLL(self.amdhip64_path)
            self._amdhip64.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
            self._amdhip64.hipGetDeviceCount.restype = ctypes.c_int
        count = ctypes.c_int(0)
        rc = self._amdhip64.hipGetDeviceCount(ctypes.byref(count))
        self._check(rc, "hipGetDeviceCount")
        return int(count.value)


def execute_via_wgsl(kernel_wgsl: str, entry: str, buffers: dict[int, object],
                     workgroups: tuple[int, ...], outputs: dict[int, tuple],
                     *, driver=None, uniforms=frozenset()) -> dict[int, object]:
    """Fallback execution of equivalent WGSL on live hardware (universal bridge)."""
    from atlas.silicon.wgpu_driver import get_wgpu_driver

    drv = driver or get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    pipeline = drv.compile_compute(kernel_wgsl, entry_point=entry)
    gpu_buffers, ordered = {}, []
    for binding in sorted(buffers):
        data = buffers[binding]
        import numpy as np

        if binding in uniforms:
            gpu_buffers[binding] = drv.create_uniform_buffer(np.ascontiguousarray(data))
        elif binding in outputs:
            gpu_buffers[binding] = drv.create_storage_buffer(
                np.ascontiguousarray(data), read_only=False)
        else:
            gpu_buffers[binding] = drv.create_storage_buffer(
                np.ascontiguousarray(data), read_only=True)
        ordered.append(gpu_buffers[binding])
    drv.dispatch(pipeline, ordered, workgroups)
    result = {}
    for binding, (dtype, shape) in outputs.items():
        result[binding] = drv.read_buffer(gpu_buffers[binding], dtype, shape)
    return result


__all__ = [
    "HipRtcError", "HipRtcUnavailableError", "HipRtcDriver",
    "hipify_cuda_source", "find_libraries", "execute_via_wgsl",
    "HIPIFY_REPLACEMENTS",
]
