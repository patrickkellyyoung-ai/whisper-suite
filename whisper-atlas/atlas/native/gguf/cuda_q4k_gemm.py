"""CUDA/NVRTC tiled Q4_K prefill GEMM (ATLAS3-022-R2).

Computes Y[M,N] = X[M,K] * W[N,K]^T where W is stored as Q4_K blocks
(144 bytes per 256 weights: d fp16, dmin fp16, 12 scale bytes, 128 quant bytes).

Kernel: 16x16 thread tiles. For each 256-wide K block, the tile loads X rows and
dequantises the W rows into shared memory, syncs, then accumulates. Everything
is driven through the CUDA driver API (nvcuda.dll) and NVRTC (nvrtc64_120_0.dll),
loaded with ctypes from the torch\\lib directory. No nvcc, cupy, or llama.cpp.
"""

from __future__ import annotations

import ctypes
import os
import struct
import sys
from typing import List, Sequence

QK_K = 256
BLOCK_BYTES = 144
TILE = 16
TORCH_LIB = r"C:\Users\Kelly\AppData\Local\Programs\Python\Python312\Lib\site-packages\torch\lib"

ERR_SHAPE = "bad_shape"
ERR_CUDA = "cuda_error"

CUDA_SRC = r"""
#define TILE 16
#define QK_K 256

__device__ __forceinline__ float half_to_float(unsigned short h) {
    unsigned int sign = (h >> 15) & 1u, exp = (h >> 10) & 31u, man = h & 1023u;
    float v;
    if (exp == 0u) v = ldexpf((float)man, -24);
    else if (exp == 31u) v = man ? __int_as_float(0x7fc00000) : __int_as_float(0x7f800000);
    else v = ldexpf((float)(man | 1024u), (int)exp - 25);
    return sign ? -v : v;
}

extern "C" __global__ void q4k_gemm(const float* __restrict__ X, const unsigned char* __restrict__ W,
                                    float* __restrict__ Y, int M, int N, int nblk) {
    __shared__ float sX[TILE][QK_K];
    __shared__ float sW[TILE][QK_K];
    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * TILE + tx;
    int m = blockIdx.y * TILE + ty;
    int n = blockIdx.x * TILE + tx;
    float acc = 0.0f;
    for (int b = 0; b < nblk; ++b) {
        // Load the X tile: 16 rows x 256 columns, 256 threads, 16 values each.
        for (int r = 0; r < TILE; ++r) {
            int row = blockIdx.y * TILE + r;
            int col = b * QK_K + tid;
            sX[r][tid] = (row < M) ? X[(size_t)row * (nblk * QK_K) + col] : 0.0f;
        }
        // Dequantise the W tile: thread tid decodes weight tid of block b for 16 rows.
        for (int r = 0; r < TILE; ++r) {
            int wrow = blockIdx.x * TILE + r;
            float v = 0.0f;
            if (wrow < N) {
                const unsigned char* blk = W + ((size_t)wrow * nblk + b) * 144;
                unsigned short hd = blk[0] | (blk[1] << 8);
                unsigned short hm = blk[2] | (blk[3] << 8);
                float d = half_to_float(hd);
                float dmin = half_to_float(hm);
                const unsigned char* sc = blk + 4;
                const unsigned char* qs = blk + 16;
                int i = tid;
                int group = i >> 6, within = i & 63;
                int high = within >> 5, l = within & 31;
                int sub = 2 * group + high;
                int s, mn;
                if (sub < 4) { s = sc[sub] & 63; mn = sc[sub + 4] & 63; }
                else { s = (sc[sub + 4] & 0x0F) | ((sc[sub - 4] >> 6) << 4);
                       mn = (sc[sub + 4] >> 4) | ((sc[sub] >> 6) << 4); }
                unsigned char byte = qs[group * 32 + l];
                int nib = high ? (byte >> 4) : (byte & 0x0F);
                v = d * (float)s * (float)nib - dmin * (float)mn;
            }
            sW[r][tid] = v;
        }
        __syncthreads();
        if (m < M && n < N) {
            for (int k = 0; k < QK_K; ++k) acc += sX[ty][k] * sW[tx][k];
        }
        __syncthreads();
    }
    if (m < M && n < N) Y[(size_t)m * N + n] = acc;
}
"""


class CudaKernelError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _scale_min(j: int, sc: bytes):
    if j < 4:
        return sc[j] & 63, sc[j + 4] & 63
    return (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)


def dequant_block(block: bytes) -> List[float]:
    """CPU Q4_K dequantisation of one 144-byte block (same arithmetic as the kernel)."""
    if len(block) != BLOCK_BYTES:
        raise CudaKernelError(ERR_SHAPE, f"a Q4_K block is {BLOCK_BYTES} bytes")
    d, dmin = struct.unpack("<ee", block[0:4])
    sc = block[4:16]
    qs = block[16:144]
    out = []
    for i in range(QK_K):
        group, within = divmod(i, 64)
        high, l = divmod(within, 32)
        s, mn = _scale_min(2 * group + high, sc)
        byte = qs[group * 32 + l]
        nib = (byte >> 4) if high else (byte & 0x0F)
        out.append(d * s * nib - dmin * mn)
    return out


def gemm_ref(X: Sequence[float], M: int, K: int, W: bytes, N: int) -> List[float]:
    """CPU reference: Y = X W^T, row-major, with W as N rows of Q4_K blocks."""
    _check(M, N, K, X, W)
    nblk = K // QK_K
    Y = [0.0] * (M * N)
    rows = []
    for n in range(N):
        dense = []
        for b in range(nblk):
            off = (n * nblk + b) * BLOCK_BYTES
            dense.extend(dequant_block(W[off:off + BLOCK_BYTES]))
        rows.append(dense)
    for m in range(M):
        xr = X[m * K:(m + 1) * K]
        for n in range(N):
            Y[m * N + n] = sum(a * b for a, b in zip(xr, rows[n]))
    return Y


def _check(M, N, K, X, W):
    if M <= 0 or N <= 0 or K <= 0 or K % QK_K:
        raise CudaKernelError(ERR_SHAPE, "M, N, K must be positive and K a multiple of 256")
    if len(X) != M * K:
        raise CudaKernelError(ERR_SHAPE, f"X has {len(X)} values, expected {M * K}")
    if len(W) != N * (K // QK_K) * BLOCK_BYTES:
        raise CudaKernelError(ERR_SHAPE, "W byte count does not match N x K Q4_K blocks")


# ---- ctypes bindings for NVRTC and the CUDA driver ----------------------------

def _load():
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(TORCH_LIB)
    # NVRTC finds nvrtc-builtins64_124.dll through the normal search path, so add it too.
    if TORCH_LIB not in os.environ.get("PATH", ""):
        os.environ["PATH"] = TORCH_LIB + os.pathsep + os.environ.get("PATH", "")
    nvrtc = ctypes.CDLL(os.path.join(TORCH_LIB, "nvrtc64_120_0.dll"))
    cuda = ctypes.WinDLL("nvcuda.dll")
    return nvrtc, cuda


def _check_cu(res, what):
    if res != 0:
        raise CudaKernelError(ERR_CUDA, f"{what} failed with code {res}")


def compile_ptx(src: str, arch: str = "compute_86") -> bytes:
    nvrtc, _ = _load()
    prog = ctypes.c_void_p()
    r = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"q4k_gemm.cu", 0, None, None)
    _check_cu(r, "nvrtcCreateProgram")
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode())
    r = nvrtc.nvrtcCompileProgram(prog, 1, opts)
    if r != 0:
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        raise CudaKernelError(ERR_CUDA, "NVRTC compile failed: " + buf.value.decode(errors="replace"))
    size = ctypes.c_size_t()
    _check_cu(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size)), "nvrtcGetPTXSize")
    buf = ctypes.create_string_buffer(size.value)
    _check_cu(nvrtc.nvrtcGetPTX(prog, buf), "nvrtcGetPTX")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return buf.value


def launch_gemm(X: Sequence[float], M: int, K: int, W: bytes, N: int) -> List[float]:
    _check(M, N, K, X, W)
    _, cuda = _load()
    _check_cu(cuda.cuInit(0), "cuInit")
    dev = ctypes.c_int()
    _check_cu(cuda.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    _check_cu(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
    try:
        ptx = compile_ptx(CUDA_SRC)
        mod = ctypes.c_void_p()
        _check_cu(cuda.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")
        fn = ctypes.c_void_p()
        _check_cu(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"q4k_gemm"), "cuModuleGetFunction")

        import array
        xa = array.array("f", X)
        x_bytes = xa.tobytes()
        wbuf = bytes(W)
        d_x, d_w, d_y = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
        _check_cu(cuda.cuMemAlloc_v2(ctypes.byref(d_x), len(x_bytes)), "cuMemAlloc X")
        _check_cu(cuda.cuMemAlloc_v2(ctypes.byref(d_w), len(wbuf)), "cuMemAlloc W")
        _check_cu(cuda.cuMemAlloc_v2(ctypes.byref(d_y), M * N * 4), "cuMemAlloc Y")
        _check_cu(cuda.cuMemcpyHtoD_v2(d_x, x_bytes, len(x_bytes)), "copy X")
        _check_cu(cuda.cuMemcpyHtoD_v2(d_w, wbuf, len(wbuf)), "copy W")
        nblk = K // QK_K
        # Keep every kernel argument in a named variable that outlives the launch.
        p_x, p_w, p_y = d_x, d_w, d_y
        a_m, a_n, a_nblk = ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(nblk)
        arg_ptrs = [ctypes.byref(p_x), ctypes.byref(p_w), ctypes.byref(p_y),
                    ctypes.byref(a_m), ctypes.byref(a_n), ctypes.byref(a_nblk)]
        args = (ctypes.c_void_p * 6)(*[ctypes.cast(a, ctypes.c_void_p) for a in arg_ptrs])
        grid = ((N + TILE - 1) // TILE, (M + TILE - 1) // TILE, 1)
        _check_cu(cuda.cuLaunchKernel(fn, grid[0], grid[1], 1, TILE, TILE, 1, 0, None, args, None),
                  "cuLaunchKernel")
        _check_cu(cuda.cuCtxSynchronize(), "cuCtxSynchronize")
        out = ctypes.create_string_buffer(M * N * 4)
        _check_cu(cuda.cuMemcpyDtoH_v2(out, d_y, M * N * 4), "copy Y")
        for p in (d_x, d_w, d_y):
            cuda.cuMemFree_v2(p)
        cuda.cuModuleUnload(mod)
        return list(array.array("f", out.raw))
    finally:
        cuda.cuCtxDestroy_v2(ctx)


def main() -> int:
    """Run the ATLAS3-022-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parents[3] / "tests" / "test_atlas3_022_cuda_q4k.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("ATLAS3-022-R2 PASS: CUDA/NVRTC tiled Q4_K prefill GEMM verified on GPU")
    return 0


if __name__ == "__main__":
    sys.exit(main())
