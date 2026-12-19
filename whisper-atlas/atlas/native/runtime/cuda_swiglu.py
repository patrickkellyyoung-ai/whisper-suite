"""CUDA fused SwiGLU / GeGLU activation and elementwise multiply (ATLAS3-046-R2).

Given a gate tensor ``gate`` and an up-projection ``up`` of the same shape, the
feed-forward gating step computes elementwise:

    SwiGLU:  out = silu(gate) * up      silu(x) = x / (1 + exp(-x))
    GeGLU:   out = gelu(gate) * up      gelu(x) = 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))

The CUDA kernel fuses both activations, so the intermediate activation never
touches global memory. The main body processes ``float4`` vectors (16-byte
aligned buffers, guaranteed by cuMemAlloc) with one thread per vector; a scalar
grid-stride tail handles the remaining ``n % 4`` elements. Inputs are clamped
where the activations saturate so exp/tanh never overflow.

Launch path (no external Python packages): the CUDA C source is compiled to PTX
with NVRTC through ctypes, loaded with the CUDA driver API (cuModuleLoadData),
and executed with cuLaunchKernel over cuMemAlloc buffers. ``compile_ptx`` and
the driver object are injectable for offline tests. When NVRTC or a CUDA
device is missing, a clear ``CudaUnavailableError`` is raised.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

MODES = {"swiglu": 0, "geglu": 1}
WORKGROUP = 256
VEC = 4
KERNEL_NAME = "swiglu_kernel"


class CudaSwiGLUError(ValueError):
    """Raised for invalid inputs (mode, shape, dtype, non-finite values)."""


class CudaUnavailableError(RuntimeError):
    """Raised when NVRTC or a CUDA driver/device is not available."""


class CudaDriverError(RuntimeError):
    """Raised when a CUDA driver call returns a non-zero status."""


CUDA_SWIGLU_SRC = r"""
// Fused SwiGLU / GeGLU gate: out[i] = act(gate[i]) * up[i]
// mode 0 = SwiGLU (SiLU gate), mode 1 = GeGLU (tanh-approximation GELU gate)
#include <cuda_runtime.h>

__device__ __forceinline__ float silu_f(float x) {
    if (x < -40.0f) {
        return 0.0f;
    }
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
    if (x > 10.0f) {
        return x;
    }
    if (x < -10.0f) {
        return 0.0f;
    }
    const float c = 0.7978845608028654f;  // sqrt(2 / pi)
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float swiglu_act(float x, int mode) {
    return (mode == 0) ? silu_f(x) : gelu_tanh_f(x);
}

extern "C" __global__ void swiglu_kernel(
        const float* __restrict__ gate,
        const float* __restrict__ up,
        float* __restrict__ out,
        int n,
        int mode) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int vec_n = n >> 2;

    // Vectorised main body: gate/up/out are 16-byte aligned (cuMemAlloc).
    const float4* gate4 = reinterpret_cast<const float4*>(gate);
    const float4* up4 = reinterpret_cast<const float4*>(up);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int i = tid; i < vec_n; i += stride) {
        const float4 g = gate4[i];
        const float4 u = up4[i];
        float4 r;
        r.x = swiglu_act(g.x, mode) * u.x;
        r.y = swiglu_act(g.y, mode) * u.y;
        r.z = swiglu_act(g.z, mode) * u.z;
        r.w = swiglu_act(g.w, mode) * u.w;
        out4[i] = r;
    }

    // Scalar tail for the remaining n % 4 elements.
    for (int i = (vec_n << 2) + tid; i < n; i += stride) {
        out[i] = swiglu_act(gate[i], mode) * up[i];
    }
}
""".strip()


def cuda_source() -> str:
    """Return the CUDA C kernel source."""
    return CUDA_SWIGLU_SRC


# ---- validation & reference ---------------------------------------------------

def validate(gate: np.ndarray, up: np.ndarray, mode: str) -> int:
    """Validate inputs and return the element count."""
    if mode not in MODES:
        raise CudaSwiGLUError(f"mode must be one of {sorted(MODES)}")
    if not isinstance(gate, np.ndarray) or not isinstance(up, np.ndarray):
        raise CudaSwiGLUError("gate and up must be numpy arrays")
    if gate.shape != up.shape or gate.size == 0:
        raise CudaSwiGLUError("gate and up must be non-empty and the same shape")
    for name, arr in (("gate", gate), ("up", up)):
        if arr.dtype != np.float32:
            raise CudaSwiGLUError(f"{name} must be float32")
        if not np.all(np.isfinite(arr)):
            raise CudaSwiGLUError(f"{name} contains non-finite values")
    return int(gate.size)


def reference(gate: np.ndarray, up: np.ndarray, mode: str) -> np.ndarray:
    """float64 reference without saturation clamps (for tests)."""
    g = np.asarray(gate, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    if mode == "swiglu":
        with np.errstate(over="ignore"):
            act = g / (1.0 + np.exp(-g))
    else:
        act = 0.5 * g * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (g + 0.044715 * g ** 3)))
    return act * u


def grid_size(n: int, block: int = WORKGROUP) -> int:
    """Number of thread blocks covering ``n`` elements."""
    if isinstance(block, bool) or not isinstance(block, int) or block < 1:
        raise CudaSwiGLUError("block size must be a positive integer")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise CudaSwiGLUError("n must be a non-negative integer")
    return (n + block - 1) // block


# ---- NVRTC compilation --------------------------------------------------------

def _find_library(names) -> Optional[ctypes.CDLL]:
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _nvrtc_candidates():
    names = []
    found = ctypes.util.find_library("nvrtc")
    if found:
        names.append(found)
    if os.name == "nt":
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            bindir = Path(cuda_path) / "bin"
            if bindir.is_dir():
                names.extend(str(p) for p in sorted(bindir.glob("nvrtc64_*.dll"), reverse=True))
        names.extend(["nvrtc64_120_0.dll", "nvrtc64_110_0.dll", "nvrtc64_100_0.dll", "nvrtc.dll"])
    else:
        names.extend(["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.11"])
    return names


def _nvrtc_log(lib: Any, prog: Any) -> str:
    size = ctypes.c_size_t()
    if lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size)) != 0 or size.value == 0:
        return ""
    buf = ctypes.create_string_buffer(size.value)
    if lib.nvrtcGetProgramLog(prog, buf) != 0:
        return ""
    return buf.value.decode("utf-8", errors="replace").strip()


def compile_ptx(source: str, arch: Optional[str] = None) -> bytes:
    """Compile CUDA C source to PTX with NVRTC."""
    lib = _find_library(_nvrtc_candidates())
    if lib is None:
        raise CudaUnavailableError("NVRTC library not found (install the CUDA toolkit or add it to PATH)")
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode("utf-8"),
                                b"cuda_swiglu.cu", 0, None, None)
    if rc != 0:
        raise CudaDriverError(f"nvrtcCreateProgram failed with status {rc}")
    try:
        options = [f"--gpu-architecture={arch}".encode("utf-8")] if arch else []
        opt_array = (ctypes.c_char_p * len(options))(*options) if options else None
        rc = lib.nvrtcCompileProgram(prog, len(options), opt_array)
        log = _nvrtc_log(lib, prog)
        if rc != 0:
            raise CudaDriverError(f"NVRTC compilation failed (status {rc}): {log}")
        size = ctypes.c_size_t()
        rc = lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
        if rc != 0:
            raise CudaDriverError(f"nvrtcGetPTXSize failed with status {rc}")
        buf = ctypes.create_string_buffer(size.value)
        rc = lib.nvrtcGetPTX(prog, buf)
        if rc != 0:
            raise CudaDriverError(f"nvrtcGetPTX failed with status {rc}")
        return buf.raw[:size.value].rstrip(b"\x00")
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


# ---- CUDA driver wrapper -------------------------------------------------------

def _cuda_driver_candidates():
    if os.name == "nt":
        return ["nvcuda.dll"]
    return ["libcuda.so.1", "libcuda.so"]


class CudaDriver:
    """Minimal ctypes binding to the CUDA driver API for one device/context."""

    def __init__(self, device_index: int = 0) -> None:
        lib = _find_library(_cuda_driver_candidates())
        if lib is None:
            raise CudaUnavailableError("CUDA driver library not found (nvcuda.dll / libcuda.so.1)")
        self._lib = lib
        self._check(lib.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(lib.cuDeviceGet(ctypes.byref(dev), int(device_index)), "cuDeviceGet")
        ctx = ctypes.c_void_p()
        rc = lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
        if rc != 0:
            raise CudaUnavailableError(f"no CUDA device available (cuDevicePrimaryCtxRetain status {rc})")
        self._check(lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        self._context = ctx

    def _check(self, status: int, call: str) -> None:
        if status != 0:
            raise CudaDriverError(f"{call} failed with CUDA status {status}")

    def load_module(self, ptx: bytes) -> Any:
        module = ctypes.c_void_p()
        self._check(self._lib.cuModuleLoadData(ctypes.byref(module), bytes(ptx)), "cuModuleLoadData")
        return module

    def function(self, module: Any, name: str) -> Any:
        fn = ctypes.c_void_p()
        self._check(self._lib.cuModuleGetFunction(ctypes.byref(fn), module, name.encode("ascii")),
                    "cuModuleGetFunction")
        return fn

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        ptr = ctypes.c_uint64()
        self._check(self._lib.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(max(1, int(nbytes)))),
                    "cuMemAlloc")
        return ptr

    def copy_h2d(self, ptr: Any, data: bytes) -> None:
        self._check(self._lib.cuMemcpyHtoD_v2(ptr, data, ctypes.c_size_t(len(data))), "cuMemcpyHtoD")

    def copy_d2h(self, ptr: Any, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(int(nbytes))
        self._check(self._lib.cuMemcpyDtoH_v2(buf, ptr, ctypes.c_size_t(int(nbytes))), "cuMemcpyDtoH")
        return buf.raw

    def free(self, ptr: Any) -> None:
        self._check(self._lib.cuMemFree_v2(ptr), "cuMemFree")

    def launch(self, fn: Any, blocks: int, block: int, gate_ptr: Any, up_ptr: Any,
               out_ptr: Any, n: int, mode: int) -> None:
        n_c = ctypes.c_int(int(n))
        mode_c = ctypes.c_int(int(mode))
        params = (ctypes.c_void_p * 5)(
            ctypes.cast(ctypes.pointer(gate_ptr), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(up_ptr), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(out_ptr), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(n_c), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(mode_c), ctypes.c_void_p),
        )
        self._check(
            self._lib.cuLaunchKernel(fn, int(blocks), 1, 1, int(block), 1, 1, 0, None, params, None),
            "cuLaunchKernel",
        )


class CudaSwiGLUKernel:
    """Compiles and runs the fused CUDA SwiGLU/GeGLU kernel."""

    def __init__(self, arch: Optional[str] = None, compiler: Optional[Callable[..., bytes]] = None,
                 driver: Optional[Any] = None) -> None:
        self._compiler = compiler or compile_ptx
        self._driver = driver if driver is not None else CudaDriver()
        self._ptx = self._compiler(cuda_source(), arch)
        if not self._ptx:
            raise CudaUnavailableError("NVRTC produced empty PTX")
        self._module = self._driver.load_module(self._ptx)
        self._function = self._driver.function(self._module, KERNEL_NAME)

    def __call__(self, gate: np.ndarray, up: np.ndarray, mode: str = "swiglu") -> np.ndarray:
        n = validate(gate, up, mode)
        g_flat = np.ascontiguousarray(gate, dtype=np.float32).reshape(-1)
        u_flat = np.ascontiguousarray(up, dtype=np.float32).reshape(-1)
        nbytes = g_flat.nbytes
        driver = self._driver
        g_ptr = driver.alloc(nbytes)
        u_ptr = driver.alloc(nbytes)
        o_ptr = driver.alloc(nbytes)
        try:
            driver.copy_h2d(g_ptr, g_flat.tobytes())
            driver.copy_h2d(u_ptr, u_flat.tobytes())
            driver.launch(self._function, grid_size(n, WORKGROUP), WORKGROUP,
                          g_ptr, u_ptr, o_ptr, n, MODES[mode])
            raw = driver.copy_d2h(o_ptr, nbytes)
        finally:
            for ptr in (g_ptr, u_ptr, o_ptr):
                try:
                    driver.free(ptr)
                except Exception:  # noqa: BLE001 - never mask the original failure
                    pass
        out = np.frombuffer(raw, dtype=np.float32).copy()
        return out.reshape(gate.shape)


def launch_swiglu(gate: np.ndarray, up: np.ndarray, mode: str = "swiglu",
                  kernel: Optional[Any] = None) -> np.ndarray:
    """Validate inputs, then run the CUDA kernel (or an injected kernel)."""
    validate(gate, up, mode)
    if kernel is None:
        kernel = CudaSwiGLUKernel()
    return kernel(gate, up, mode)


def main() -> int:
    """Run the ATLAS3-046-R2 suite and print the pass token only on success."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    suite = root / "tests" / "test_atlas3_046_cuda_swiglu.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("ATLAS3_046_R2_CUDA_SWIGLU_OK: fused CUDA SwiGLU/GeGLU kernel & launcher verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
