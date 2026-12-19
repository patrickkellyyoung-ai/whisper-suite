import math
import struct

Q8_0_BLOCK_SIZE = 32

CUDA_Q8_0_MATVEC_KERNEL = r"""
extern "C" __global__
void q8_0_matvec_warp_shuffle(
    const int8_t* __restrict__ qs,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int blocks_per_row
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float acc = 0.0f;
    int row_block_offset = row * blocks_per_row;

    for (int b = warp_id; b < blocks_per_row; b += num_warps) {
        int block_idx = row_block_offset + b;
        float d = scales[block_idx];
        int base = block_idx * 32 + lane;
        acc += d * static_cast<float>(qs[base]) * x[b * 32 + lane];
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    }

    __shared__ float warp_sums[32];
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; ++w) {
            total += warp_sums[w];
        }
        y[row] = total;
    }
}
"""


def quantize_q8_0(vec: list[float]) -> tuple[list[float], list[int]]:
    if len(vec) % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(f"Vector length {len(vec)} must be a multiple of {Q8_0_BLOCK_SIZE}")
    scales: list[float] = []
    quants: list[int] = []
    for i in range(0, len(vec), Q8_0_BLOCK_SIZE):
        block = vec[i : i + Q8_0_BLOCK_SIZE]
        amax = max(abs(v) for v in block)
        d = amax / 127.0 if amax > 0.0 else 0.0
        inv_d = (1.0 / d) if d > 0.0 else 0.0
        scales.append(d)
        for v in block:
            q = max(-127, min(127, int(round(v * inv_d))))
            quants.append(q)
    return scales, quants


def q8_0_matvec_cpu(
    scales: list[float],
    quants: list[int],
    x: list[float],
    rows: int,
    cols: int,
) -> list[float]:
    if cols % Q8_0_BLOCK_SIZE != 0 or len(x) != cols:
        raise ValueError("Invalid dimensions for Q8_0 matvec")
    blocks_per_row = cols // Q8_0_BLOCK_SIZE
    out: list[float] = []
    for r in range(rows):
        acc = 0.0
        row_b = r * blocks_per_row
        for b in range(blocks_per_row):
            d = scales[row_b + b]
            q_base = (row_b + b) * Q8_0_BLOCK_SIZE
            x_base = b * Q8_0_BLOCK_SIZE
            dot = 0.0
            for lane in range(Q8_0_BLOCK_SIZE):
                dot += quants[q_base + lane] * x[x_base + lane]
            acc += d * dot
        out.append(acc)
    return out


class Q80MatVecKernel:
    """Warp-shuffle Q8_0 MatVec kernel with NVRTC source & CPU reference fallback."""

    def __init__(self):
        self.kernel_source = CUDA_Q8_0_MATVEC_KERNEL

    def forward(
        self,
        scales: list[float],
        quants: list[int],
        x: list[float],
        rows: int,
        cols: int,
    ) -> list[float]:
        return q8_0_matvec_cpu(scales, quants, x, rows, cols)
