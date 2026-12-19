"""Fused Gate+Up SwiGLU projection single-dispatch CUDA kernel (ATLAS3-138-R2).

A transformer MI-style MLP block computes two linear projections of the same
input and then gates one by the other:

    gate = X @ W_gate^T          # [M, N]
    up   = X @ W_up^T            # [M, N]
    out  = silu(gate) * up       # [M, N]

Done naively this is three kernel launches (gate GEMM, up GEMM, SwiGLU) and
writes both [M, N] intermediates to global memory. This module fuses all three
into a single CUDA kernel launched once per call: each thread block owns a
``BM x BN`` output tile and accumulates the gate and up dot products together
while streaming the input row tile and both weight tiles through shared memory.
The activation is applied to the accumulators in registers, so only the final
``[M, N]`` output ever reaches global memory.

The kernel is compiled from CUDA C to PTX at runtime with NVRTC through ctypes
and executed through the CUDA driver API (``nvcuda.dll`` / ``libcuda.so.1``).
Both the NVRTC library and the driver are located automatically, including the
DLLs bundled inside PyTorch's ``torch/lib`` directory on Windows. ``compile_ptx``
and the driver object are injectable, so the dispatch/validation logic can be
tested offline too.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

ACTIVATIONS = {"swiglu": 0, "geglu": 1}
BM = 32          # rows per output tile
BN = 8           # output columns per tile (per projection)
BK = 32          # reduction chunk in shared memory
THREADS_X = BM   # threadIdx.x indexes rows
THREADS_Y = BN   # threadIdx.y indexes columns
THREADS = THREADS_X * THREADS_Y
KERNEL_NAME = "fused_gate_up_kernel"


class FusedGateUpError(ValueError):
    """Raised for invalid shapes, dtypes, activations or non-finite inputs."""


class CudaUnavailableError(RuntimeError):
    """Raised when NVRTC or a CUDA driver/device is not available."""


class CudaDriverError(RuntimeError):
    """Raised when a CUDA driver or NVRTC call returns a non-zero status."""


CUDA_FUSED_GATE_UP_SRC = r"""
// Fused gate+up projection with SwiGLU (or GeGLU) activation in one launch.
// X: [M, K] row-major, W: [2*N, K] row-major where rows [0, N) are the gate
// projection and rows [N, 2N) are the up projection, out: [M, N] row-major.
// Uses NVRTC built-ins only (no cuda_runtime.h needed).

#define BM 32
#define BN 8
#define BK 32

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

extern "C" __global__ void fused_gate_up_kernel(
        const float* __restrict__ x,
        const float* __restrict__ w,
        float* __restrict__ out,
        int m, int n, int k,
        int mode) {
    __shared__ float xs[BM][BK];
    __shared__ float wgs[BN][BK];
    __shared__ float wus[BN][BK];

    const int tx = threadIdx.x;          // 0..BM-1 -> row within tile
    const int ty = threadIdx.y;          // 0..BN-1 -> column within tile
    const int tid = tx * BN + ty;        // 0..THREADS-1
    const int row = blockIdx.y * BM + tx;
    const int col = blockIdx.x * BN + ty;
    const int ktiles = (k + BK - 1) / BK;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int t = 0; t < ktiles; ++t) {
        const int k0 = t * BK;

        // Cooperative load of the X tile: BM*BK / THREADS = 4 loads per thread.
        #pragma unroll
        for (int i = 0; i < (BM * BK) / (BM * BN); ++i) {
            const int idx = tid + i * (BM * BN);
            const int r = idx / BK;
            const int c = idx % BK;
            const int gr = blockIdx.y * BM + r;
            const int gk = k0 + c;
            float v = 0.0f;
            if (gr < m && gk < k) {
                v = x[gr * k + gk];
            }
            xs[r][c] = v;
        }

        // Cooperative load of the gate and up weight tiles: BN*BK / THREADS = 1
        // load per thread for each projection.
        {
            const int idx = tid;
            const int r = idx / BK;
            const int c = idx % BK;
            const int gk = k0 + c;
            float vg = 0.0f;
            float vu = 0.0f;
            if (r < BN && (blockIdx.x * BN + r) < n && gk < k) {
                vg = w[(blockIdx.x * BN + r) * k + gk];
                vu = w[(n + blockIdx.x * BN + r) * k + gk];
            }
            wgs[r][c] = vg;
            wus[r][c] = vu;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float xv = xs[tx][kk];
            acc_g += xv * wgs[ty][kk];
            acc_u += xv * wus[ty][kk];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        const float act = (mode == 0) ? silu_f(acc_g) : gelu_tanh_f(acc_g);
        out[row * n + col] = act * acc_u;
    }
}
""".strip()

def cuda_source() -> str:
    """Return the CUDA C kernel source."""
    return CUDA_FUSED_GATE_UP_SRC


# ---- validation & reference ---------------------------------------------------

def validate(x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray,
             mode: str) -> tuple[int, int, int]:
    """Validate inputs and return ``(m, k, n)``."""
    if mode not in ACTIVATIONS:
        raise FusedGateUpError(f"mode must be one of {sorted(ACTIVATIONS)}")
    for name, arr in (("x", x), ("w_gate", w_gate), ("w_up", w_up)):
        if not isinstance(arr, np.ndarray):
            raise FusedGateUpError(f"{name} must be a numpy array")
        if arr.dtype != np.float32:
            raise FusedGateUpError(f"{name} must be float32")
        if arr.ndim != 2:
            raise FusedGateUpError(f"{name} must be 2-D")
        if arr.size == 0:
            raise FusedGateUpError(f"{name} must be non-empty")
        if not np.all(np.isfinite(arr)):
            raise FusedGateUpError(f"{name} contains non-finite values")
    if x.shape[1] != w_gate.shape[1] or x.shape[1] != w_up.shape[1]:
        raise FusedGateUpError("x, w_gate and w_up must share the input width K")
    if w_gate.shape != w_up.shape:
        raise FusedGateUpError("w_gate and w_up must have the same shape [N, K]")
    return int(x.shape[0]), int(x.shape[1]), int(w_gate.shape[0])


def reference(x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray,
              mode: str = "swiglu") -> np.ndarray:
    """float64 numpy reference for the fused gate+up projection."""
    x64 = np.asarray(x, dtype=np.float64)
    gate = x64 @ np.asarray(w_gate, dtype=np.float64).T
    up = x64 @ np.asarray(w_up, dtype=np.float64).T
    if mode == "swiglu":
        act = gate / (1.0 + np.exp(-gate))
    else:
        act = 0.5 * gate * (1.0 + np.tanh(
            np.sqrt(2.0 / np.pi) * (gate + 0.044715 * gate ** 3)))
    return act * up


def launch_grid(m: int, n: int) -> tuple[int, int]:
    """Return ``(grid_x, grid_y)`` covering the ``[m, n]`` output."""
    if isinstance(m, bool) or not isinstance(m, int) or m < 0:
        raise FusedGateUpError("m must be a non-negative integer")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise FusedGateUpError("n must be a non-negative integer")
    return (n + BN - 1) // BN, (m + BM - 1) // BM


def pack_weights(w_gate: np.ndarray, w_up: np.ndarray) -> np.ndarray:
    """Stack gate and up weights into one contiguous ``[2N, K]`` weight matrix."""
    if w_gate.shape != w_up.shape or w_gate.ndim != 2:
        raise FusedGateUpError("w_gate and w_up must be 2-D with the same shape")
    return np.ascontiguousarray(np.vstack([w_gate, w_up]), dtype=np.float32)


# ---- NVRTC compilation --------------------------------------------------------

def _torch_lib_dirs() -> list[Path]:
    """Library directories bundled with PyTorch (Windows wheels ship NVRTC here)."""
    dirs: list[Path] = []
    try:
        import torch  # noqa: WPS433 - optional dependency
    except Exception:  # noqa: BLE001
        torch = None
    if torch is not None:
        cand = Path(torch.__file__).resolve().parent / "lib"
        if cand.is_dir():
            dirs.append(cand)
    for env in ("TORCH_LIB",):
        val = os.environ.get(env)
        if val and Path(val).is_dir():
            dirs.append(Path(val))
    return dirs


def _add_dll_dirs() -> None:
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        for d in _torch_lib_dirs():
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass


def _nvrtc_candidates() -> list[str]:
    names: list[str] = []
    libdirs = _torch_lib_dirs()
    for d in libdirs:
        names.extend(str(p) for p in sorted(d.glob("nvrtc64_*.dll"), reverse=True))
    found = ctypes.util.find_library("nvrtc")
    if found:
        names.append(found)
    if os.name == "nt":
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            bindir = Path(cuda_path) / "bin"
            if bindir.is_dir():
                names.extend(str(p) for p in sorted(bindir.glob("nvrtc64_*.dll"), reverse=True))
        names.extend([str(d / "nvrtc64_120_0.dll") for d in libdirs])
        names.extend(["nvrtc64_120_0.dll", "nvrtc64_110_0.dll", "nvrtc64_100_0.dll", "nvrtc.dll"])
    else:
        names.extend([str(d / "libnvrtc.so") for d in libdirs])
        names.extend(["libnvrtc.so", "libnvrtc.so.12", "libnvrtc.so.11"])
    return names


def _find_library(names) -> Optional[ctypes.CDLL]:
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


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
    _add_dll_dirs()
    lib = _find_library(_nvrtc_candidates())
    if lib is None:
        raise CudaUnavailableError(
            "NVRTC library not found (install the CUDA toolkit, or PyTorch with CUDA)")
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode("utf-8"),
                                b"fused_gate_up.cu", 0, None, None)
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


# ---- CUDA driver wrapper ------------------------------------------------------

def _cuda_driver_candidates() -> list[str]:
    if os.name == "nt":
        return ["nvcuda.dll"]
    return ["libcuda.so.1", "libcuda.so"]


class CudaDriver:
    """Minimal ctypes binding to the CUDA driver API for one device/context."""

    def __init__(self, device_index: int = 0) -> None:
        _add_dll_dirs()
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
        self._device = dev

    def _check(self, status: int, call: str) -> None:
        if status != 0:
            raise CudaDriverError(f"{call} failed with CUDA status {status}")

    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self._check(self._lib.cuDeviceGetName(buf, 256, self._device), "cuDeviceGetName")
        return buf.value.decode("utf-8", errors="replace")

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

    def launch(self, fn: Any, grid: tuple[int, int], block: tuple[int, int],
               x_ptr: Any, w_ptr: Any, out_ptr: Any,
               m: int, n: int, k: int, mode: int) -> None:
        m_c = ctypes.c_int(int(m))
        n_c = ctypes.c_int(int(n))
        k_c = ctypes.c_int(int(k))
        mode_c = ctypes.c_int(int(mode))
        params = (ctypes.c_void_p * 7)(
            ctypes.cast(ctypes.pointer(x_ptr), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(w_ptr), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(out_ptr), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(m_c), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(n_c), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(k_c), ctypes.c_void_p),
            ctypes.cast(ctypes.pointer(mode_c), ctypes.c_void_p),
        )
        self._check(
            self._lib.cuLaunchKernel(fn, int(grid[0]), int(grid[1]), 1,
                                     int(block[0]), int(block[1]), 1,
                                     0, None, params, None),
            "cuLaunchKernel",
        )


class FusedGateUpKernel:
    """Compiles and runs the fused gate+up SwiGLU/GeGLU CUDA kernel."""

    def __init__(self, arch: Optional[str] = None, compiler: Optional[Callable[..., bytes]] = None,
                 driver: Optional[Any] = None) -> None:
        self._compiler = compiler or compile_ptx
        self._driver = driver if driver is not None else CudaDriver()
        self._ptx = self._compiler(cuda_source(), arch)
        if not self._ptx:
            raise CudaUnavailableError("NVRTC produced empty PTX")
        self._module = self._driver.load_module(self._ptx)
        self._function = self._driver.function(self._module, KERNEL_NAME)

    def __call__(self, x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray,
                 mode: str = "swiglu") -> np.ndarray:
        m, k, n = validate(x, w_gate, w_up, mode)
        x_flat = np.ascontiguousarray(x, dtype=np.float32)
        w_packed = pack_weights(w_gate, w_up)
        x_bytes = x_flat.nbytes
        w_bytes = w_packed.nbytes
        out_bytes = int(m) * int(n) * 4
        driver = self._driver
        x_ptr = w_ptr = out_ptr = None
        try:
            x_ptr = driver.alloc(x_bytes)
            w_ptr = driver.alloc(w_bytes)
            out_ptr = driver.alloc(out_bytes)
            driver.copy_h2d(x_ptr, x_flat.tobytes())
            driver.copy_h2d(w_ptr, w_packed.tobytes())
            driver.launch(self._function, launch_grid(m, n), (THREADS_X, THREADS_Y),
                          x_ptr, w_ptr, out_ptr, m, n, k, ACTIVATIONS[mode])
            raw = driver.copy_d2h(out_ptr, out_bytes)
        finally:
            for ptr in (x_ptr, w_ptr, out_ptr):
                if ptr is not None:
                    try:
                        driver.free(ptr)
                    except Exception:  # noqa: BLE001 - never mask the original failure
                        pass
        return np.frombuffer(raw, dtype=np.float32).copy().reshape(m, n)


def launch_gate_up(x: np.ndarray, w_gate: np.ndarray, w_up: np.ndarray,
                   mode: str = "swiglu", kernel: Optional[Any] = None) -> np.ndarray:
    """Validate inputs, then run the fused CUDA kernel (or an injected kernel)."""
    validate(x, w_gate, w_up, mode)
    if kernel is None:
        kernel = FusedGateUpKernel()
    return kernel(x, w_gate, w_up, mode)


def producer_consumer_cost(m: int, n: int, k: int) -> dict:
    """Static work estimates for the fused launch versus three unfused launches."""
    tiles = ((n + BN - 1) // BN) * ((m + BM - 1) // BM)
    ktiles = (k + BK - 1) // BK
    flops = 2.0 * m * n * k * 2 + 4.0 * m * n  # two GEMMs + silu*up
    unfused_launches = 3  # gate GEMM, up GEMM, swiglu
    unfused_global_traffic = (m * k + n * k + m * n) * 4 * 2 + (n * k * 2 + m * n) * 4 \
        + (m * n * 2 + m * n) * 4  # rough bytes moved by the naive pipeline
    fused_global_traffic = (m * k + 2 * n * k + m * n) * 4
    return {
        "launches": 1,
        "unfused_launches": unfused_launches,
        "launch_reduction": unfused_launches,
        "tiles": tiles,
        "ktiles": ktiles,
        "flops": flops,
        "fused_bytes": fused_global_traffic,
        "unfused_bytes": unfused_global_traffic,
        "global_memory_saved": unfused_global_traffic - fused_global_traffic,
    }


def main() -> int:
    """Run the ATLAS3-138-R2 suite (real GPU required) and print the pass token."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    suite = root / "tests" / "test_atlas3_138_fused_gate_up.py"
    env = dict(os.environ)
    env["ATLAS_REQUIRE_GPU"] = "1"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", str(suite)],
                         capture_output=True, text=True, env=env)
    print(res.stdout[-1500:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    if "skipped" in res.stdout or "passed" not in res.stdout:
        print("GPU tests did not run; refusing to print pass token", file=sys.stderr)
        return 1
    print("ATLAS3_138_R2_FUSED_GATE_UP_OK: fused gate+up SwiGLU CUDA kernel verified on GPU")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
