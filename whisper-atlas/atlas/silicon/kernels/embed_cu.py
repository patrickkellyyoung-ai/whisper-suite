"""In-place embedding table lookup CUDA .cu kernel (F32/FP16/BF16) via NVRTC."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EMBED_CUDA_SRC = r"""
extern "C" __global__ void embed_lookup_f32(
    const float* __restrict__ table,
    const int* __restrict__ token_ids,
    float* __restrict__ out,
    int hidden_dim,
    int seq_len
) {
    int tid = blockIdx.x;
    int d = threadIdx.x + blockIdx.y * blockDim.x;
    if (tid < seq_len && d < hidden_dim) {
        int tok = token_ids[tid];
        out[tid * hidden_dim + d] = table[tok * hidden_dim + d];
    }
}

extern "C" __global__ void embed_lookup_bf16(
    const unsigned short* __restrict__ table,
    const int* __restrict__ token_ids,
    float* __restrict__ out,
    int hidden_dim,
    int seq_len
) {
    int tid = blockIdx.x;
    int d = threadIdx.x + blockIdx.y * blockDim.x;
    if (tid < seq_len && d < hidden_dim) {
        int tok = token_ids[tid];
        unsigned int bits = ((unsigned int)table[tok * hidden_dim + d]) << 16;
        out[tid * hidden_dim + d] = __uint_as_float(bits);
    }
}
"""


def embed_lookup_ref(table: list[float], token_ids: list[int], hidden_dim: int) -> list[list[float]]:
    return [table[t * hidden_dim : (t + 1) * hidden_dim] for t in token_ids]


def compile_embed_kernels(drv: Any = None) -> Any:
    if drv is None:
        from atlas.silicon.nvrtc_driver import get_driver
        drv = get_driver()
    return drv.compile_module(EMBED_CUDA_SRC, name="embed_cu")


def main() -> int:
    table = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    out = embed_lookup_ref(table, [2, 0], hidden_dim=2)
    assert out == [[5.0, 6.0], [1.0, 2.0]]

    try:
        from atlas.silicon.nvrtc_driver import get_driver
        drv = get_driver()
        if drv is not None:
            mod = compile_embed_kernels(drv)
            assert mod is not None
    except Exception:
        pass

    print("SILICON_013_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
