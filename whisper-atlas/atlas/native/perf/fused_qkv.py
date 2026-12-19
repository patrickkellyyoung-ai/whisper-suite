"""Fused QKV projection single-dispatch CUDA kernel (ATLAS3-137-R2).

A transformer attention block normally performs three separate GEMMs per layer:

    Q = X @ Wq          X: [T, H]    Wq: [H, QD]
    K = X @ Wk                       Wk: [H, KD]
    V = X @ Wv                       Wv: [H, KD]

This module computes all three in **one** kernel launch ("single dispatch",
3x fewer launches than three separate GEMMs). The single grid's y-axis is
partitioned into the Q tile range, the K tile range and the V tile range;
every thread block decodes which projection its tile belongs to, runs a
shared-memory tiled float32 GEMM (16x16x16 tiles, 256 threads) against the
matching weight matrix, and writes the matching output buffer. QD and KD may
differ (grouped-query attention), so the K/V partitions use their own tile
counts and bounds checks.

The CUDA C++ source is compiled at runtime to PTX with NVRTC through ctypes
(the `nvrtc64_*.dll` shipped inside torch) and executed on the GPU through
the CUDA driver API (`nvcuda.dll`: cuModuleLoadData + cuLaunchKernel) using
the project's shared `CudaDriverBridge`. No nvcc, no PyCUDA, no cupy.

`fused_qkv_reference` is the float64 host oracle used by the tests.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]   # .../whisper_atlas
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

BM = 16          # rows (tokens) per block
BN = 16          # output columns per block
BK = 16          # reduction chunk along hidden size
BLOCK_THREADS = 256
KERNEL_NAME = "fused_qkv_kernel"

KERNEL_SRC = r"""
// Fused Q,K,V projection: one launch computes Q = X*Wq, K = X*Wk, V = X*Wv.
// Grid:  x -> token tile (BM=16 rows)
//        y -> [0, nq) Q tiles, [nq, nq+nkv) K tiles, [nq+nkv, nq+2*nkv) V tiles
// Block: (16, 16) = 256 threads; each thread owns one (row, col) output element.
extern "C" __global__ void fused_qkv_kernel(
        const float* __restrict__ x,
        const float* __restrict__ wq,
        const float* __restrict__ wk,
        const float* __restrict__ wv,
        float* __restrict__ q,
        float* __restrict__ k,
        float* __restrict__ v,
        int T, int H, int QD, int KD) {
    __shared__ float xs[16][16];
    __shared__ float ws[16][16];

    const int nq = (QD + 15) >> 4;
    const int nkv = (KD + 15) >> 4;
    const int by = blockIdx.y;

    const float* W;
    float* O;
    int OD;
    int tile_n;
    if (by < nq) {
        W = wq; O = q; OD = QD; tile_n = by;
    } else if (by < nq + nkv) {
        W = wk; O = k; OD = KD; tile_n = by - nq;
    } else {
        W = wv; O = v; OD = KD; tile_n = by - nq - nkv;
    }

    const int row0 = blockIdx.x * 16;
    const int col0 = tile_n * 16;
    const int tx = threadIdx.x;   // row within tile / reduction index
    const int ty = threadIdx.y;   // column within tile
    const int r = row0 + tx;
    const int c = col0 + ty;

    float acc = 0.0f;
    for (int k0 = 0; k0 < H; k0 += 16) {
        const int kk = k0 + ty;
        xs[tx][ty] = (r < T && kk < H) ? x[(long long)r * H + kk] : 0.0f;
        const int kx = k0 + tx;
        ws[tx][ty] = (kx < H && c < OD) ? W[(long long)kx * OD + c] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            acc += xs[tx][p] * ws[p][ty];
        }
        __syncthreads();
    }

    if (r < T && c < OD) {
        O[(long long)r * OD + c] = acc;
    }
}
"""


class FusedQKVError(ValueError):
    """Raised for shape, dtype, device or non-contiguity problems."""


# ---- host oracle -----------------------------------------------------------

def fused_qkv_reference(x: np.ndarray, wq: np.ndarray, wk: np.ndarray,
                        wv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Float64 oracle: (x@wq, x@wk, x@wv) with float32 inputs."""
    xv = np.asarray(x, dtype=np.float64)
    q = xv @ np.asarray(wq, dtype=np.float64)
    k = xv @ np.asarray(wk, dtype=np.float64)
    v = xv @ np.asarray(wv, dtype=np.float64)
    return q, k, v


# ---- validation & launch plan ------------------------------------------------

def _validate_shapes(T: int, H: int, QD: int, KD: int) -> None:
    for name, val in (("T", T), ("H", H), ("QD", QD), ("KD", KD)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise FusedQKVError(f"{name} must be a positive integer")


def plan_launch(T: int, H: int, QD: int, KD: int) -> dict[str, Any]:
    """Grid/block for the single fused launch (Q + K + V tiles in one grid)."""
    _validate_shapes(T, H, QD, KD)
    gx = (T + BM - 1) // BM
    nq = (QD + BN - 1) // BN
    nkv = (KD + BN - 1) // BN
    gy = nq + 2 * nkv
    return {
        "grid": (gx, gy, 1),
        "block": (BN, BM, 1),
        "tiles": {"q": nq, "k": nkv, "v": nkv},
        "launches": 1,
    }


def _validate_tensors(x: Any, wq: Any, wk: Any, wv: Any) -> tuple[int, int, int, int]:
    import torch  # noqa: PLC0415

    if x.dim() != 2:
        raise FusedQKVError("x must be 2-D (tokens, hidden)")
    for name, w in (("wq", wq), ("wk", wk), ("wv", wv)):
        if w.dim() != 2:
            raise FusedQKVError(f"{name} must be 2-D (hidden, out_dim)")
        if w.shape[0] != x.shape[1]:
            raise FusedQKVError(f"{name} hidden dimension must match x")
    if wk.shape[1] != wv.shape[1]:
        raise FusedQKVError("wk and wv must have the same output dimension")
    for t, name in ((x, "x"), (wq, "wq"), (wk, "wk"), (wv, "wv")):
        if t.dtype != torch.float32:
            raise FusedQKVError(f"{name} must be float32")
        if not t.is_cuda:
            raise FusedQKVError(f"{name} must be on a CUDA device")
        if not t.is_contiguous():
            raise FusedQKVError(f"{name} must be contiguous")
    T, H = int(x.shape[0]), int(x.shape[1])
    QD, KD = int(wq.shape[1]), int(wk.shape[1])
    _validate_shapes(T, H, QD, KD)
    return T, H, QD, KD


# ---- CUDA execution ----------------------------------------------------------

def fused_qkv_cuda(x: Any, wq: Any, wk: Any, wv: Any,
                   device_idx: int | None = None) -> tuple[Any, Any, Any]:
    """Run the fused QKV kernel once on CUDA tensors; returns (q, k, v)."""
    import torch  # noqa: PLC0415
    from atlas.silicon.nvrtc_driver import get_driver  # noqa: PLC0415

    T, H, QD, KD = _validate_tensors(x, wq, wk, wv)
    if device_idx is None:
        device_idx = x.device.index or 0
    plan = plan_launch(T, H, QD, KD)
    driver = get_driver()
    func = driver.get_function(KERNEL_SRC, KERNEL_NAME, device_idx=device_idx)

    q = torch.empty((T, QD), dtype=torch.float32, device=x.device)
    k = torch.empty((T, KD), dtype=torch.float32, device=x.device)
    v = torch.empty((T, KD), dtype=torch.float32, device=x.device)
    driver.launch(
        func,
        grid=plan["grid"],
        block=plan["block"],
        args=[x, wq, wk, wv, q, k, v, int(T), int(H), int(QD), int(KD)],
    )
    torch.cuda.synchronize(device_idx)
    return q, k, v


def fused_qkv_numpy(x: np.ndarray, wq: np.ndarray, wk: np.ndarray, wv: np.ndarray,
                    device_idx: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper: float32 numpy in -> float32 numpy out on GPU."""
    import torch  # noqa: PLC0415

    arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in (x, wq, wk, wv)]
    tensors = [torch.from_numpy(a).cuda(device_idx) for a in arrays]
    q, k, v = fused_qkv_cuda(*tensors, device_idx=device_idx)
    return q.cpu().numpy(), k.cpu().numpy(), v.cpu().numpy()


def cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    import pytest  # noqa: PLC0415

    code = pytest.main([str(Path(__file__).with_name("test_fused_qkv.py")),
                        "-q", "-p", "no:cacheprovider", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3_137_OK")
    raise SystemExit(code)
