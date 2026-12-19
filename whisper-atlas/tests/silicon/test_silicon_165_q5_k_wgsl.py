"""Q5_K fused WGSL GEMV against an independent bit-layout CPU decoder."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver
from atlas.silicon.wgpu.kernels.q5_k_wgsl import (
    BLOCK_BYTES, Q5_K_GEMV_WGSL, dequantize_q5_k_cpu, q5_k_gemv,
    q5_k_gemv_cpu,
)


def make_blocks(seed: int, rows: int, blocks_per_row: int) -> bytes:
    rng = np.random.default_rng(seed)
    blocks = np.zeros((rows, blocks_per_row, BLOCK_BYTES), dtype=np.uint8)
    for block in blocks.reshape(-1, BLOCK_BYTES):
        struct.pack_into("<e", block, 0, float(rng.uniform(0.001, 0.02)))
        struct.pack_into("<e", block, 2, float(rng.uniform(0.001, 0.02)))
        block[4:16] = rng.integers(0, 256, size=12, dtype=np.uint8)
        block[16:48] = rng.integers(0, 256, size=32, dtype=np.uint8)
        block[48:176] = rng.integers(0, 256, size=128, dtype=np.uint8)
    return blocks.tobytes()


def vulkan_adapters() -> list[object]:
    return [info for info in WgpuComputeDriver.list_adapters()
            if info.backend_type.casefold() == "vulkan"]


def test_decoder_and_cpu_gemv_are_finite_and_consistent() -> None:
    rows, k = 3, 512
    packed = make_blocks(165_001, rows, k // 256)
    vector = np.random.default_rng(165_002).normal(0, 0.02, k).astype(np.float32)
    matrix = dequantize_q5_k_cpu(packed).reshape(rows, k)
    np.testing.assert_allclose(q5_k_gemv_cpu(packed, vector, rows, k), matrix @ vector,
                               rtol=2e-6, atol=2e-6)
    assert np.isfinite(matrix).all()


def test_fused_q5_k_gemv_matches_oracle_on_each_vulkan_adapter() -> None:
    adapters = vulkan_adapters()
    if not adapters:
        pytest.skip("Vulkan adapter unavailable")
    rows, k = 4, 512
    for seed in (165_011, 165_012):
        packed = make_blocks(seed, rows, k // 256)
        vector = np.random.default_rng(seed + 100).normal(0, 0.025, k).astype(np.float32)
        expected = q5_k_gemv_cpu(packed, vector, rows, k)
        for info in adapters:
            driver = WgpuComputeDriver(adapter_index=info.index, prefer_backend="Vulkan")
            actual = q5_k_gemv(packed, vector, rows, k, driver=driver)
            error = float(np.max(np.abs(actual - expected)))
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-4,
                                       err_msg=f"{info.device} Vulkan seed={seed}")
            assert actual.shape == (rows,) and np.isfinite(actual).all()
            print(f"[SILICON-165 PASS] {info.device} Vulkan seed={seed} max_abs_diff={error:.3e}")


@pytest.mark.parametrize("packed,vector,rows,k", [
    (bytes(176), np.zeros(256, np.float32), 0, 256),
    (bytes(176), np.zeros(255, np.float32), 1, 256),
    (bytes(176), np.zeros(256, np.float32), 1, 255),
])
def test_rejects_invalid_gemv_dimensions(packed, vector, rows: int, k: int) -> None:
    with pytest.raises(ValueError):
        q5_k_gemv_cpu(packed, vector, rows, k)


def test_shader_fuses_decode_with_projection() -> None:
    assert "fn scale_min" in Q5_K_GEMV_WGSL
    assert "let high = byte_at" in Q5_K_GEMV_WGSL
    assert "acc += x[i] * value" in Q5_K_GEMV_WGSL
    assert "dequantized_matrix" not in Q5_K_GEMV_WGSL


def main() -> int:
    result = pytest.main([__file__, "-q", "-s", "-p", "no:cacheprovider"])
    if result != pytest.ExitCode.OK:
        return int(result)
    print("SILICON-165 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
