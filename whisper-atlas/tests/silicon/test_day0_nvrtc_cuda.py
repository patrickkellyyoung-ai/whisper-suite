"""Day-0 Proof: Compile & run a 100% original CUDA C++ Fused RMSNorm kernel on RTX 3050 via NVRTC."""
from __future__ import annotations

import ctypes
import torch
from atlas.silicon.nvrtc_driver import get_driver

RMSNORM_CU = r"""
extern "C" __global__ void atlas_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int hidden_dim,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float smem[];

    const float* row_x = x + row * hidden_dim;
    float* row_out = out + row * hidden_dim;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        float v = row_x[i];
        sum_sq += v * v;
    }
    smem[tid] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / (float)hidden_dim + eps);

    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        row_out[i] = row_x[i] * inv_rms * w[i];
    }
}
"""


def test_day0_original_cuda_rmsnorm_on_all_gpus() -> None:
    assert torch.cuda.is_available()
    drv = get_driver()
    rows, hidden = 16, 4096
    eps = 1e-6

    for dev_idx in range(torch.cuda.device_count()):
        dev = f"cuda:{dev_idx}"
        x = torch.randn(rows, hidden, device=dev, dtype=torch.float32)
        w = torch.randn(hidden, device=dev, dtype=torch.float32)
        out = torch.empty_like(x)

        fn = drv.get_function(RMSNORM_CU, "atlas_rmsnorm_f32", device_idx=dev_idx)
        block_x = 256
        drv.launch(
            fn,
            grid=(rows, 1, 1),
            block=(block_x, 1, 1),
            args=[x, w, out, ctypes.c_int32(hidden), ctypes.c_float(eps)],
            shared_mem=block_x * 4,
            stream_ptr=torch.cuda.current_stream(dev_idx).cuda_stream,
        )
        torch.cuda.synchronize(dev_idx)

        ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w
        max_diff = (out - ref).abs().max().item()
        assert max_diff < 1e-5, f"cuda:{dev_idx} RMSNorm mismatch: {max_diff}"
