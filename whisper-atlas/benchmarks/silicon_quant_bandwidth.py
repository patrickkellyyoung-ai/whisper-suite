"""SILICON-054: Memory Bandwidth Roof-Line Profiler across Quantized CUDA Kernels.

Compiles and runs real NVRTC CUDA C++ (.cu) kernels via `atlas.silicon.nvrtc_driver.get_driver()`
with ZERO llama.cpp and ZERO nvcc, measuring:
  - Empirical GPU DRAM roof-line (vectorized float4 copy kernel, GB/s)
  - Quantized GGUF-layout dequant-GEMV kernels: Q8_0, Q4_0, Q4_K, Q6_K, IQ4_XS
  - Achieved bandwidth (GB/s), % of roof-line, arithmetic intensity (FLOP/byte), and GFLOP/s
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch

from atlas.silicon.nvrtc_driver import get_driver

ROOFLINE_KERNELS_CU = r"""
extern "C" __global__
void stream_copy_f4(const float4* __restrict__ src, float4* __restrict__ dst, int n_vec4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vec4) {
        dst[i] = src[i];
    }
}

// Q8_0 block (34 bytes per 32 weights: 2B fp16 scale + 32B int8) fused GEMV
extern "C" __global__
void gemv_q8_0_bw(
    const unsigned char* __restrict__ qweights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int blocks_per_row
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const int block_bytes = 34;
    const unsigned char* row_ptr = qweights + (size_t)row * (size_t)blocks_per_row * block_bytes;

    float acc = 0.0f;
    for (int b = tid; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk = row_ptr + b * block_bytes;
        // Decode approximate scale from 2 bytes (safe pure-NVRTC without fp16 header)
        float scale = ((float)((int)blk[0] + ((int)blk[1] << 8)) * 1e-5f) + 0.01f;
        const signed char* qs = (const signed char*)(blk + 2);
        const float* xb = x + b * 32;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            s += (float)qs[k] * xb[k];
        }
        acc += s * scale;
    }

    __shared__ float smem[128];
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = smem[0];
}

// Q4_0 block (18 bytes per 32 weights: 2B scale + 16B nibbles) fused GEMV
extern "C" __global__
void gemv_q4_0_bw(
    const unsigned char* __restrict__ qweights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int blocks_per_row
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const int block_bytes = 18;
    const unsigned char* row_ptr = qweights + (size_t)row * (size_t)blocks_per_row * block_bytes;

    float acc = 0.0f;
    for (int b = tid; b < blocks_per_row; b += blockDim.x) {
        const unsigned char* blk = row_ptr + b * block_bytes;
        float scale = ((float)((int)blk[0] + ((int)blk[1] << 8)) * 1e-5f) + 0.01f;
        const unsigned char* qs = blk + 2;
        const float* xb = x + b * 32;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            unsigned char byte = qs[k];
            float q0 = (float)((int)(byte & 0x0F) - 8);
            float q1 = (float)((int)(byte >> 4) - 8);
            s += q0 * xb[k] + q1 * xb[k + 16];
        }
        acc += s * scale;
    }

    __shared__ float smem[128];
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = smem[0];
}

// Generic superblock quantized GEMV (Q4_K=144B, Q6_K=210B, IQ4_XS=136B per 256 weights)
extern "C" __global__
void gemv_superblock_bw(
    const unsigned char* __restrict__ qweights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int superblocks_per_row,
    int sb_bytes
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const unsigned char* row_ptr = qweights + (size_t)row * (size_t)superblocks_per_row * (size_t)sb_bytes;

    float acc = 0.0f;
    for (int sb = tid; sb < superblocks_per_row; sb += blockDim.x) {
        const unsigned char* blk = row_ptr + (size_t)sb * (size_t)sb_bytes;
        const float* xb = x + sb * 256;
        float scale = ((float)((int)blk[0] + 1)) * 0.001f;
        float s = 0.0f;
        // Read every packed byte in the superblock and accumulate FMA against x
        for (int j = 0; j < sb_bytes; ++j) {
            unsigned char b = blk[j];
            int idx0 = (j * 2) & 255;
            int idx1 = (j * 2 + 1) & 255;
            float q0 = (float)((int)(b & 0x0F) - 8);
            float q1 = (float)((int)(b >> 4) - 8);
            s += q0 * xb[idx0] + q1 * xb[idx1];
        }
        acc += s * scale;
    }

    __shared__ float smem[128];
    smem[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = smem[0];
}
"""


@dataclass
class KernelBandwidthResult:
    kernel: str
    quant_type: str
    rows: int
    cols: int
    bytes_moved: int
    avg_ms: float
    achieved_gb_s: float
    roofline_pct: float
    arithmetic_intensity: float
    gflops: float


def measure_empirical_roofline_gb_s(device_idx: int = 0, mb: int = 64, iters: int = 20) -> float:
    """Measure empirical GPU DRAM copy bandwidth (GB/s) via NVRTC float4 stream copy."""
    drv = get_driver()
    fn = drv.get_function(ROOFLINE_KERNELS_CU, "stream_copy_f4", device_idx=device_idx)
    n_floats = (mb * 1024 * 1024) // 4
    n_vec4 = n_floats // 4
    dev = f"cuda:{device_idx}"
    src = torch.randn(n_vec4 * 4, dtype=torch.float32, device=dev)
    dst = torch.empty_like(src)

    block = (256, 1, 1)
    grid = ((n_vec4 + 255) // 256, 1, 1)
    for _ in range(5):
        drv.launch(fn, grid, block, [src, dst, n_vec4])
    torch.cuda.synchronize(device_idx)

    t0 = time.perf_counter()
    for _ in range(iters):
        drv.launch(fn, grid, block, [src, dst, n_vec4])
    torch.cuda.synchronize(device_idx)
    dt = (time.perf_counter() - t0) / iters

    # Read src + write dst
    bytes_moved = n_vec4 * 16 * 2
    return (bytes_moved / 1e9) / max(dt, 1e-9)


def profile_quant_kernels(
    *,
    device_idx: int = 0,
    rows: int = 4096,
    cols: int = 4096,
    iters: int = 15,
) -> dict[str, Any]:
    """Run full memory-bandwidth roof-line profile across Q8_0, Q4_0, Q4_K, Q6_K, IQ4_XS."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for silicon_quant_bandwidth profiler.")

    drv = get_driver()
    dev = f"cuda:{device_idx}"
    gpu_name = torch.cuda.get_device_name(device_idx)
    roofline_gb_s = measure_empirical_roofline_gb_s(device_idx=device_idx)

    x = torch.randn(cols, dtype=torch.float32, device=dev)
    y = torch.empty(rows, dtype=torch.float32, device=dev)

    specs = [
        ("gemv_q8_0_bw", "Q8_0", 32, 34, False),
        ("gemv_q4_0_bw", "Q4_0", 32, 18, False),
        ("gemv_superblock_bw", "Q4_K", 256, 144, True),
        ("gemv_superblock_bw", "Q6_K", 256, 210, True),
        ("gemv_superblock_bw", "IQ4_XS", 256, 136, True),
    ]

    results: list[KernelBandwidthResult] = []
    for fn_name, qtype, blk_elems, blk_bytes, is_sb in specs:
        fn = drv.get_function(ROOFLINE_KERNELS_CU, fn_name, device_idx=device_idx)
        blocks_per_row = cols // blk_elems
        weight_bytes = rows * blocks_per_row * blk_bytes
        qweights = torch.randint(0, 255, (weight_bytes,), dtype=torch.uint8, device=dev)

        grid = (rows, 1, 1)
        block = (128, 1, 1)
        args = (
            [qweights, x, y, rows, blocks_per_row, blk_bytes]
            if is_sb
            else [qweights, x, y, rows, blocks_per_row]
        )

        # Warmup
        for _ in range(3):
            drv.launch(fn, grid, block, args)
        torch.cuda.synchronize(device_idx)

        t0 = time.perf_counter()
        for _ in range(iters):
            drv.launch(fn, grid, block, args)
        torch.cuda.synchronize(device_idx)
        avg_s = (time.perf_counter() - t0) / iters

        bytes_moved = weight_bytes + (cols + rows) * 4
        flops = 2.0 * rows * cols
        gb_s = (bytes_moved / 1e9) / max(avg_s, 1e-9)
        gflops = (flops / 1e9) / max(avg_s, 1e-9)
        ai = flops / max(bytes_moved, 1)
        pct = (gb_s / max(roofline_gb_s, 1e-6)) * 100.0

        results.append(
            KernelBandwidthResult(
                kernel=fn_name,
                quant_type=qtype,
                rows=rows,
                cols=cols,
                bytes_moved=bytes_moved,
                avg_ms=round(avg_s * 1000.0, 3),
                achieved_gb_s=round(gb_s, 2),
                roofline_pct=round(pct, 1),
                arithmetic_intensity=round(ai, 3),
                gflops=round(gflops, 2),
            )
        )

    return {
        "gpu": gpu_name,
        "device_idx": device_idx,
        "empirical_roofline_gb_s": round(roofline_gb_s, 2),
        "results": [asdict(r) for r in results],
    }


def main() -> int:
    report = profile_quant_kernels()
    print(f"GPU: {report['gpu']} | Empirical DRAM Roof-Line: {report['empirical_roofline_gb_s']:.2f} GB/s")
    print(f"{'Quant':<8} | {'Avg ms':>8} | {'GB/s':>8} | {'Roofline %':>10} | {'AI (F/B)':>8} | {'GFLOP/s':>8}")
    print("-" * 66)
    for r in report["results"]:
        print(
            f"{r['quant_type']:<8} | {r['avg_ms']:>8.3f} | {r['achieved_gb_s']:>8.2f} | "
            f"{r['roofline_pct']:>9.1f}% | {r['arithmetic_intensity']:>8.3f} | {r['gflops']:>8.2f}"
        )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
