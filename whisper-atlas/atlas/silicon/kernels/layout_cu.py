"""Fused copy-transpose & contiguous layout CUDA `.cu` kernels (SILICON-012).

Compiled at runtime via `atlas.silicon.nvrtc_driver.get_driver()` (zero nvcc, zero llama.cpp).
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import List, Sequence

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from atlas.silicon.nvrtc_driver import get_driver  # noqa: E402

LAYOUT_CU_SOURCE = r"""
extern "C" __global__ void copy_transpose_2d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        int c = idx % cols;
        dst[c * rows + r] = src[r * cols + c];
    }
}

extern "C" __global__ void contiguous_strided_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols,
    int stride0,
    int stride1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        int c = idx % cols;
        dst[idx] = src[r * stride0 + c * stride1];
    }
}
"""


def _nvcuda():
    lib = ctypes.WinDLL("nvcuda.dll")
    lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.cuMemAlloc_v2.restype = ctypes.c_int
    lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
    lib.cuMemFree_v2.restype = ctypes.c_int
    lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    lib.cuMemcpyHtoD_v2.restype = ctypes.c_int
    lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemcpyDtoH_v2.restype = ctypes.c_int
    lib.cuCtxSynchronize.argtypes = []
    lib.cuCtxSynchronize.restype = ctypes.c_int
    return lib


def _cu_alloc(lib, nbytes: int) -> int:
    ptr = ctypes.c_uint64(0)
    rc = lib.cuMemAlloc_v2(ctypes.byref(ptr), nbytes)
    if rc != 0:
        raise RuntimeError(f"cuMemAlloc_v2 failed with {rc}")
    return int(ptr.value)


def _c_f32_array(values: Sequence[float]) -> ctypes.Array:
    arr_t = ctypes.c_float * len(values)
    return arr_t(*[float(v) for v in values])


def gpu_transpose_2d(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Transpose a 2D f32 matrix on GPU using `copy_transpose_2d_f32`."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return []

    flat_src = [float(v) for row in matrix for v in row]
    total = rows * cols
    nbytes = total * 4

    drv = get_driver()
    fn = drv.get_function(LAYOUT_CU_SOURCE, "copy_transpose_2d_f32")
    lib = _nvcuda()

    d_src = _cu_alloc(lib, nbytes)
    d_dst = _cu_alloc(lib, nbytes)
    try:
        src_arr = _c_f32_array(flat_src)
        lib.cuMemcpyHtoD_v2(d_src, ctypes.cast(src_arr, ctypes.c_void_p), nbytes)
        block = 256
        grid = (total + block - 1) // block
        drv.launch(
            fn,
            grid=(grid, 1, 1),
            block=(block, 1, 1),
            args=[
                ctypes.c_uint64(d_src),
                ctypes.c_uint64(d_dst),
                ctypes.c_int32(rows),
                ctypes.c_int32(cols),
            ],
        )
        lib.cuCtxSynchronize()
        out_buf = (ctypes.c_float * total)()
        lib.cuMemcpyDtoH_v2(ctypes.cast(out_buf, ctypes.c_void_p), d_dst, nbytes)
    finally:
        lib.cuMemFree_v2(d_src)
        lib.cuMemFree_v2(d_dst)

    flat_out = [float(out_buf[i]) for i in range(total)]
    return [flat_out[c * rows : (c + 1) * rows] for c in range(cols)]


def gpu_contiguous_strided_copy(
    flat_src: Sequence[float],
    rows: int,
    cols: int,
    stride0: int,
    stride1: int,
) -> List[float]:
    """Copy a strided 2D f32 view into a contiguous row-major buffer on GPU."""
    total = rows * cols
    if total == 0:
        return []
    src_bytes = len(flat_src) * 4
    dst_bytes = total * 4

    drv = get_driver()
    fn = drv.get_function(LAYOUT_CU_SOURCE, "contiguous_strided_copy_f32")
    lib = _nvcuda()

    d_src = _cu_alloc(lib, src_bytes)
    d_dst = _cu_alloc(lib, dst_bytes)
    try:
        src_arr = _c_f32_array(flat_src)
        lib.cuMemcpyHtoD_v2(d_src, ctypes.cast(src_arr, ctypes.c_void_p), src_bytes)
        block = 256
        grid = (total + block - 1) // block
        drv.launch(
            fn,
            grid=(grid, 1, 1),
            block=(block, 1, 1),
            args=[
                ctypes.c_uint64(d_src),
                ctypes.c_uint64(d_dst),
                ctypes.c_int32(rows),
                ctypes.c_int32(cols),
                ctypes.c_int32(stride0),
                ctypes.c_int32(stride1),
            ],
        )
        lib.cuCtxSynchronize()
        out_buf = (ctypes.c_float * total)()
        lib.cuMemcpyDtoH_v2(ctypes.cast(out_buf, ctypes.c_void_p), d_dst, dst_bytes)
    finally:
        lib.cuMemFree_v2(d_src)
        lib.cuMemFree_v2(d_dst)

    return [float(out_buf[i]) for i in range(total)]


def main() -> int:
    mat = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ]
    transposed = gpu_transpose_2d(mat)
    assert transposed == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], f"Unexpected transpose: {transposed}"

    # Strided view: 2x2 with stride0=3, stride1=1 from a 2x3 matrix
    flat = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    contig = gpu_contiguous_strided_copy(flat, rows=2, cols=2, stride0=3, stride1=1)
    assert contig == [1.0, 2.0, 4.0, 5.0], f"Unexpected contiguous copy: {contig}"

    print("SILICON-012 PASS: fused copy-transpose & contiguous layout CUDA kernels verified on GPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
