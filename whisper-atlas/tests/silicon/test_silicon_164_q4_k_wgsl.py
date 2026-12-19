"""SILICON-164: validate fused WGSL Q4_K GEMV against the exact CPU oracle."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.kernels.q4_k_wgsl import (  # noqa: E402
    BLOCK_BYTES,
    dequantize_q4_k_cpu,
    q4_k_gemv,
    q4_k_gemv_cpu,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

PASS_TOKEN = "SILICON_164_Q4_K_WGSL_PASS"


def _packed(rows: int, k: int, seed: int = 164) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blocks = rows * (k // 256)
    raw = rng.integers(0, 256, size=(blocks, BLOCK_BYTES), dtype=np.uint8)
    # Keep scales normal and deterministic while exercising all packed scale bits.
    raw[:, 0:2] = np.frombuffer(np.float16(0.125).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(0.0625).tobytes(), dtype=np.uint8)
    raw[:, 4:16] = rng.integers(0, 256, size=(blocks, 12), dtype=np.uint8)
    return raw.reshape(-1)


def test_cpu_q4_k_decoder_and_gemv_match_known_block_values() -> None:
    block = np.zeros(BLOCK_BYTES, dtype=np.uint8)
    block[0:2] = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8)
    block[2:4] = np.frombuffer(np.float16(0.25).tobytes(), dtype=np.uint8)
    block[4] = 2
    block[8] = 1
    block[5] = 4
    block[9] = 2
    block[16:48] = 0x53
    decoded = dequantize_q4_k_cpu(block)
    np.testing.assert_allclose(decoded[:32], 2.75, rtol=0, atol=1e-6)
    np.testing.assert_allclose(decoded[32:64], 9.5, rtol=0, atol=1e-6)
    np.testing.assert_allclose(q4_k_gemv_cpu(block, np.ones(256, dtype=np.float32), 1, 256), decoded.sum(), rtol=1e-6)


def test_fused_q4_k_shader_matches_cpu_oracle_on_every_live_gpu_adapter() -> None:
    adapters = [
        item for item in WgpuComputeDriver.list_adapters()
        if item.adapter_type.upper() != "CPU"
    ]
    assert adapters, "SILICON-164 requires a live Vulkan/DX12/Metal GPU adapter"
    rows, k = 3, 512
    raw = _packed(rows, k)
    x = np.random.default_rng(5).normal(0, 0.25, size=k).astype(np.float32)
    expected = q4_k_gemv_cpu(raw, x, rows, k)
    exercised = []
    for info in adapters:
        driver = get_wgpu_driver(adapter_index=info.index, prefer_backend=info.backend_type)
        actual = q4_k_gemv(raw, x, rows, k, driver=driver)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=0.02,
                                   err_msg=f"Q4_K GEMV mismatch on {info.backend_type}/{info.device}")
        exercised.append(f"{info.backend_type}:{info.device}")
    print("live Q4_K GEMV: " + ", ".join(exercised))


@pytest.mark.parametrize(
    ("packed", "vector", "rows", "k", "message"),
    [
        (np.zeros(144, dtype=np.uint8), np.ones(256, dtype=np.float32), 0, 256, "rows"),
        (np.zeros(144, dtype=np.uint8), np.ones(256, dtype=np.float32), 1, 255, "multiple"),
        (np.zeros(143, dtype=np.uint8), np.ones(256, dtype=np.float32), 1, 256, "expected 144"),
        (np.zeros(144, dtype=np.uint8), np.ones(255, dtype=np.float32), 1, 256, "expected 256"),
    ],
)
def test_input_shape_errors_are_rejected_before_gpu_dispatch(packed, vector, rows, k, message) -> None:
    with pytest.raises(ValueError, match=message):
        q4_k_gemv(packed, vector, rows, k)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
