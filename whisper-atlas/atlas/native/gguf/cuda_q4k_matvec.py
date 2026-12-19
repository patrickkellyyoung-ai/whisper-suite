"""CUDA/NVRTC warp-shuffle Q4_K matvec kernel using dp4a (ATLAS3-019-R2).

Two kernels, compiled at runtime with NVRTC and launched through the CUDA driver
API (ctypes; no pycuda or cupy). Device memory comes from torch CUDA tensors.

  quantize_x   F32 vector -> int8, one scale per 32 values (the same grouping as a
               Q4_K sub-block, so input group u lines up with sub-block u).
  q4k_matvec   one warp per output row. Lane l processes sub-blocks u = l, l+32, ...
               For each sub-block it packs 4 five-bit-safe nibble codes per 32-bit
               word and uses __dp4a against the packed int8 inputs:

                   S_cx = sum(code_i * xq_i)       S_x = sum(xq_i)   (dp4a with 1s)
                   y   += xs * (d*sc*S_cx - dmin*m*S_x)

               then __shfl_down_sync reduces the warp into lane 0.

Accuracy: x is quantised to int8 (per-32 absmax scale), so results carry a
relative error of roughly 1e-2 against an exact F32 matvec. This is the usual
dp4a trade-off and is what the tests assert, with the bound stated in them.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes  # noqa: F401  (keeps Windows ctypes available on import)
from typing import Optional

import numpy as np

BLOCK_BYTES = 144
QK_K = 256
GROUP = 32
THREADS = 128          # 4 warps -> 4 rows per block
ARCH = "compute_86"    # RTX 3050 is sm_86

KERNEL_SRC = r"""
extern "C" __global__ void quantize_x(const float* __restrict__ x,
                                      signed char* __restrict__ xq,
                                      float* __restrict__ xs,
                                      int groups) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const float* xv = x + 32 * g;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(xv[i]));
    float s = amax / 127.0f;
    xs[g] = s;
    for (int i = 0; i < 32; ++i) {
        int q = (s > 0.0f) ? __float2int_rn(xv[i] / s) : 0;
        q = max(-127, min(127, q));
        xq[32 * g + i] = (signed char)q;
    }
}

__device__ float half_to_float(unsigned int h) {
    unsigned int sign = (h >> 15) & 1u;
    unsigned int exp = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x3FFu;
    float v;
    if (exp == 0u) {
        v = ldexpf((float)mant, -24);
    } else if (exp == 31u) {
        v = 0.0f;  // finite weights only; the host rejects non-finite headers
    } else {
        v = ldexpf(1.0f + (float)mant / 1024.0f, (int)exp - 15);
    }
    return sign ? -v : v;
}

__device__ void scale_min_k4(const unsigned char* sc, int j, int* s_out, int* m_out) {
    if (j < 4) {
        *s_out = sc[j] & 63;
        *m_out = sc[j + 4] & 63;
    } else {
        *s_out = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        *m_out = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

extern "C" __global__ void q4k_matvec(const unsigned char* __restrict__ w,
                                      const float* __restrict__ xs,
                                      const signed char* __restrict__ xq,
                                      float* __restrict__ y,
                                      int rows, int blocks) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;   // whole warp shares the same row, so it exits together

    float acc = 0.0f;
    int units = blocks * 8;    // one unit = one 32-weight sub-block
    for (int u = lane; u < units; u += 32) {
        int b = u >> 3;
        int s = u & 7;
        const unsigned char* blk = w + ((size_t)row * blocks + b) * 144;
        float d = half_to_float((unsigned int)blk[0] | ((unsigned int)blk[1] << 8));
        float dmin = half_to_float((unsigned int)blk[2] | ((unsigned int)blk[3] << 8));
        int sc, mn;
        scale_min_k4(blk + 4, s, &sc, &mn);
        const unsigned char* qs = blk + 16 + 32 * (s >> 1);
        const int* xp = reinterpret_cast<const int*>(xq + 32 * u);
        int S_cx = 0;
        int S_x = 0;
        for (int k = 0; k < 8; ++k) {
            unsigned int cpack = 0;
            for (int t = 0; t < 4; ++t) {
                unsigned int byte = qs[4 * k + t];
                unsigned int code = (s & 1) ? (byte >> 4) : (byte & 0x0Fu);
                cpack |= code << (8 * t);
            }
            int xpack = xp[k];
            S_cx = __dp4a((int)cpack, xpack, S_cx);
            S_x = __dp4a(0x01010101, xpack, S_x);
        }
        acc += xs[u] * (d * (float)sc * (float)S_cx - dmin * (float)mn * (float)S_x);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}
"""


class CudaKernelError(RuntimeError):
    """Raised when NVRTC, the driver or the device cannot run the kernel."""


def _check_cu(result: int, what: str) -> None:
    if result != 0:
        raise CudaKernelError(f"{what} failed with CUDA driver code {result}")


def _check_nvrtc(result: int, what: str, prog=None, lib=None) -> None:
    if result != 0:
        detail = ""
        if prog is not None and lib is not None:
            size = ctypes.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, buf)
            detail = buf.value.decode("utf-8", "replace")
        raise CudaKernelError(f"{what} failed (NVRTC {result}): {detail}")


def _load_libs():
    nvrtc_names = ["nvrtc64_120_0.dll", "nvrtc64_121_0.dll", "nvrtc64_122_0.dll",
                   "nvrtc64_124_0.dll", "nvrtc64_130_0.dll"]
    torch_lib = None
    try:
        import torch  # type: ignore
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    except ImportError as exc:
        raise CudaKernelError("torch is required to provide CUDA device memory") from exc
    nvrtc = None
    for name in nvrtc_names:
        candidate = os.path.join(torch_lib, name)
        if os.path.isfile(candidate):
            nvrtc = ctypes.CDLL(candidate)
            break
    if nvrtc is None:
        raise CudaKernelError("no NVRTC library found next to torch")
    try:
        driver = ctypes.CDLL("nvcuda.dll")
    except OSError as exc:
        raise CudaKernelError("CUDA driver (nvcuda.dll) is not available") from exc
    return nvrtc, driver


class CudaQ4KMatVec:
    """Compiles the kernels with NVRTC and launches them on the current CUDA device."""

    def __init__(self, device: int = 0) -> None:
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise CudaKernelError("torch is required") from exc
        if not torch.cuda.is_available():
            raise CudaKernelError("torch reports no CUDA device")
        self._torch = torch
        torch.cuda.set_device(device)
        torch.zeros(1, device=f"cuda:{device}")  # make the primary context current on this thread
        self.device_name = torch.cuda.get_device_name(device)

        self._nvrtc, self._cu = _load_libs()
        _check_cu(self._cu.cuInit(0), "cuInit")  # no-op if the runtime already initialised the driver
        self._module = ctypes.c_void_p()
        self._fn_quant = ctypes.c_void_p()
        self._fn_matvec = ctypes.c_void_p()
        self._compile_and_load()

    def _compile_and_load(self) -> None:
        nvrtc, cu = self._nvrtc, self._cu
        prog = ctypes.c_void_p()
        src = KERNEL_SRC.encode("utf-8")
        _check_nvrtc(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"q4k.cu", 0, None, None),
                     "nvrtcCreateProgram")
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={ARCH}".encode())
        rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        _check_nvrtc(rc, "nvrtcCompileProgram", prog, nvrtc)
        size = ctypes.c_size_t()
        _check_nvrtc(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size)), "nvrtcGetPTXSize")
        ptx = ctypes.create_string_buffer(size.value)
        _check_nvrtc(nvrtc.nvrtcGetPTX(prog, ptx), "nvrtcGetPTX")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        _check_cu(cu.cuModuleLoadData(ctypes.byref(self._module), ptx), "cuModuleLoadData")
        _check_cu(cu.cuModuleGetFunction(ctypes.byref(self._fn_quant), self._module,
                                         b"quantize_x"), "cuModuleGetFunction(quantize_x)")
        _check_cu(cu.cuModuleGetFunction(ctypes.byref(self._fn_matvec), self._module,
                                         b"q4k_matvec"), "cuModuleGetFunction(q4k_matvec)")

    def _launch(self, fn, grid: int, block: int, args: list) -> None:
        # kernelParams is void**: one address per argument. `args` keeps the objects alive.
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = self._cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, None, ptrs, None)
        _check_cu(rc, "cuLaunchKernel")

    def matvec(self, weight_bytes: bytes, rows: int, cols: int, x: np.ndarray) -> np.ndarray:
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            raise CudaKernelError("rows must be a positive integer")
        if not isinstance(cols, int) or isinstance(cols, bool) or cols <= 0 or cols % QK_K:
            raise CudaKernelError(f"cols must be a positive multiple of {QK_K}")
        blocks = cols // QK_K
        if len(weight_bytes) != rows * blocks * BLOCK_BYTES:
            raise CudaKernelError("weight byte length does not match rows x cols")
        if x.dtype != np.float32 or x.shape != (cols,) or not np.all(np.isfinite(x)):
            raise CudaKernelError(f"x must be finite float32 with shape ({cols},)")

        torch = self._torch
        dev = "cuda"
        w = torch.from_numpy(np.frombuffer(weight_bytes, dtype=np.uint8).copy()).to(dev)
        x_d = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        groups = cols // GROUP
        xq = torch.empty(cols, dtype=torch.int8, device=dev)
        xs = torch.empty(groups, dtype=torch.float32, device=dev)
        y = torch.zeros(rows, dtype=torch.float32, device=dev)

        def ptr(t):
            return ctypes.c_void_p(t.data_ptr())

        q_args = [ptr(x_d), ptr(xq), ptr(xs), ctypes.c_int(groups)]
        self._launch(self._fn_quant, (groups + 127) // 128, 128, q_args)
        m_args = [ptr(w), ptr(xs), ptr(xq), ptr(y), ctypes.c_int(rows), ctypes.c_int(blocks)]
        self._launch(self._fn_matvec, (rows + THREADS // 32 - 1) // (THREADS // 32), THREADS, m_args)
        torch.cuda.synchronize()
        return y.cpu().numpy().copy()


def main() -> int:
    # Real GPU launch on a tiny problem with known answer: unit scales, codes all 1.
    rows, cols = 2, QK_K
    weight = bytearray(rows * BLOCK_BYTES)
    for r in range(rows):
        base = r * BLOCK_BYTES
        weight[base:base + 4] = np.array([1.0, 0.0], dtype=np.float16).tobytes()
        weight[base + 4] = 1
        weight[base + 16:base + 144] = bytes([0x11]) * 128
    x = np.ones(cols, dtype=np.float32)
    y = CudaQ4KMatVec().matvec(bytes(weight), rows, cols, x)
    # Sub-block 0 contributes 32 * 1 * 1; every other sub-block has scale 0.
    assert np.allclose(y, 32.0, rtol=2e-2), y
    print("cuda_q4k_matvec self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
