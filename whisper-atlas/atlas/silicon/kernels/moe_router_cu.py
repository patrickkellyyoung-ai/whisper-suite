"""Deterministic native CUDA top-K softmax routing for 8..256 MoE experts."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.kernels.warp_ops import WARP_OPS_CUH
from atlas.silicon.nvrtc_driver import get_driver


MOE_ROUTER_CU = WARP_OPS_CUH + r"""
__device__ __forceinline__ bool atlas_expert_better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}
extern "C" __global__ void atlas_moe_topk(
    const float* logits, float* weights, long long* indices, int experts, int k, int renormalize) {
    __shared__ float values[256];
    __shared__ int ids[256];
    const int tid = threadIdx.x;
    const unsigned long long base = (unsigned long long)blockIdx.x * experts;
    values[tid] = tid < experts ? logits[base + tid] : __int_as_float(0xff800000);
    ids[tid] = tid;
    __syncthreads();
    for (int width = 2; width <= 256; width <<= 1) {
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            int other = tid ^ stride;
            if (other > tid) {
                bool descending = (tid & width) == 0;
                bool swap = descending
                    ? atlas_expert_better(values[other], ids[other], values[tid], ids[tid])
                    : atlas_expert_better(values[tid], ids[tid], values[other], ids[other]);
                if (swap) {
                    float v = values[tid]; values[tid] = values[other]; values[other] = v;
                    int i = ids[tid]; ids[tid] = ids[other]; ids[other] = i;
                }
            }
            __syncthreads();
        }
    }
    float probability = tid < experts ? expf(values[tid] - values[0]) : 0.0f;
    float total = atlas_silicon::block_sum(tid < (renormalize ? k : experts) ? probability : 0.0f);
    if (tid < k) {
        const unsigned long long out = (unsigned long long)blockIdx.x * k + tid;
        weights[out] = probability / total;
        indices[out] = ids[tid];
    }
}
"""


def topk_softmax(logits: torch.Tensor, k: int, *,
                 renormalize: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(weights, int64_expert_indices)`` sorted by score descending.

    Equal logits prefer the lower expert index. With renormalize=True, selected
    weights sum to one; False retains probabilities from the full softmax.
    Input is contiguous CUDA float32 with shape ``[..., experts]``. This
    inference-only API explicitly checks finite logits, causing one host sync
    before the asynchronous fused sort/softmax kernel. No CPU routing fallback.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type != "cuda" or logits.dtype != torch.float32:
        raise ValueError("logits must be CUDA float32")
    if logits.ndim < 1 or not logits.is_contiguous() or not 8 <= logits.shape[-1] <= 256:
        raise ValueError("logits must be contiguous with 8..256 experts in the last dimension")
    experts = logits.shape[-1]
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= experts:
        raise ValueError("k must be an integer in 1..experts")
    if not isinstance(renormalize, bool):
        raise ValueError("renormalize must be bool")
    if logits.requires_grad:
        raise ValueError("MoE routing is inference-only; detach logits explicitly")
    rows = logits.numel() // experts
    if rows > 2**31 - 1:
        raise ValueError("too many token rows")
    with torch.cuda.device(logits.device):
        shape = (*logits.shape[:-1], k)
        weights = torch.empty(shape, device=logits.device, dtype=torch.float32)
        indices = torch.empty(shape, device=logits.device, dtype=torch.int64)
        if rows == 0:
            return weights, indices
        if not torch.isfinite(logits).all().item():
            raise ValueError("router logits must be finite")
        driver = get_driver()
        function = driver.get_function(MOE_ROUTER_CU, "atlas_moe_topk", device_idx=logits.device.index)
        stream = torch.cuda.current_stream(logits.device)
        driver.launch(function, (rows, 1, 1), (256, 1, 1),
                      [logits, weights, indices, ctypes.c_int32(experts), ctypes.c_int32(k),
                       ctypes.c_int32(int(renormalize))], stream_ptr=stream.cuda_stream)
        logits.record_stream(stream)
        return weights, indices


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_068_moe_router.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_068_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
