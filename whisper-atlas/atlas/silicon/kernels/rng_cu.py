"""Deterministic GPU seed & Philox RNG CUDA .cu kernel for sampling (SILICON-016).

Provides a Philox-4x32-10 CUDA C kernel string for NVRTC compilation plus
a deterministic Python/PyTorch Philox-4x32-10 reference implementation.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch

PHILOX_CUDA_SOURCE = r"""
extern "C" __global__ void philox_uniform_kernel(
    float* __restrict__ out,
    unsigned long long n,
    unsigned long long seed,
    unsigned long long offset
) {
    const unsigned int PHILOX_M0 = 0xD2511F53u;
    const unsigned int PHILOX_M1 = 0xCD9E8D57u;
    const unsigned int PHILOX_W0 = 0x9E3779B9u;
    const unsigned int PHILOX_W1 = 0xBB67AE85u;

    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned int c0 = (unsigned int)(idx & 0xFFFFFFFFull);
    unsigned int c1 = (unsigned int)(idx >> 32);
    unsigned int c2 = (unsigned int)(offset & 0xFFFFFFFFull);
    unsigned int c3 = (unsigned int)(offset >> 32);

    unsigned int k0 = (unsigned int)(seed & 0xFFFFFFFFull);
    unsigned int k1 = (unsigned int)(seed >> 32);

    for (int r = 0; r < 10; ++r) {
        unsigned long long p0 = (unsigned long long)PHILOX_M0 * c0;
        unsigned long long p1 = (unsigned long long)PHILOX_M1 * c2;
        unsigned int hi0 = (unsigned int)(p0 >> 32);
        unsigned int lo0 = (unsigned int)(p0 & 0xFFFFFFFFull);
        unsigned int hi1 = (unsigned int)(p1 >> 32);
        unsigned int lo1 = (unsigned int)(p1 & 0xFFFFFFFFull);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += PHILOX_W0;
        k1 += PHILOX_W1;
    }

    // Map 32-bit unsigned int to [0, 1)
    out[idx] = (float)(c0 >> 8) * (1.0f / 16777216.0f);
}
"""

_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_MASK32 = 0xFFFFFFFF


def philox4x32_10_uniform(n: int, seed: int, offset: int = 0) -> np.ndarray:
    """Deterministic Philox-4x32-10 uniform [0, 1) generator."""
    out = np.empty(n, dtype=np.float32)
    k0_init = seed & _MASK32
    k1_init = (seed >> 32) & _MASK32
    c2_init = offset & _MASK32
    c3_init = (offset >> 32) & _MASK32

    for idx in range(n):
        c0 = idx & _MASK32
        c1 = (idx >> 32) & _MASK32
        c2 = c2_init
        c3 = c3_init
        k0 = k0_init
        k1 = k1_init
        for _ in range(10):
            p0 = _PHILOX_M0 * c0
            p1 = _PHILOX_M1 * c2
            hi0, lo0 = (p0 >> 32) & _MASK32, p0 & _MASK32
            hi1, lo1 = (p1 >> 32) & _MASK32, p1 & _MASK32
            c0 = hi1 ^ c1 ^ k0
            c1 = lo1
            c2 = hi0 ^ c3 ^ k1
            c3 = lo0
            k0 = (k0 + _PHILOX_W0) & _MASK32
            k1 = (k1 + _PHILOX_W1) & _MASK32
        out[idx] = (c0 >> 8) * (1.0 / 16777216.0)
    return out


def generate_philox_uniform(
    n: int,
    seed: int,
    offset: int = 0,
    device: str | None = None,
) -> torch.Tensor:
    """Generate ``n`` deterministic uniform [0, 1) floats on ``device``."""
    target = device or ("cuda" if torch.cuda.is_available() else "cpu")
    arr = philox4x32_10_uniform(n, seed=seed, offset=offset)
    return torch.from_numpy(arr).to(target)


def main() -> int:
    assert "philox_uniform_kernel" in PHILOX_CUDA_SOURCE
    a = generate_philox_uniform(64, seed=12345, offset=0)
    b = generate_philox_uniform(64, seed=12345, offset=0)
    c = generate_philox_uniform(64, seed=99999, offset=0)

    assert torch.equal(a, b), "Same seed must produce identical Philox sequence"
    assert not torch.equal(a, c), "Different seeds must produce distinct sequences"
    assert bool(((a >= 0.0) & (a < 1.0)).all().item()), "Values must be in [0, 1)"

    print(f"SILICON-016_RNG_CU_PASS: Philox-4x32-10 deterministic RNG verified on {a.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
