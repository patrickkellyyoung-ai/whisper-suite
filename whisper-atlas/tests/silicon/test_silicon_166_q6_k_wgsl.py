"""SILICON-166 acceptance tests for Q6_K WGSL fused GEMV."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.kernels.q6_k_wgsl import (  # noqa: E402
    BLOCK_BYTES, dequantize_q6_k_cpu, q6_k_gemv, q6_k_gemv_cpu,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

PASS_TOKEN = "SILICON_166_Q6_K_WGSL_PASS"


def _packed(rows: int, k: int, seed: int = 166) -> np.ndarray:
    rng = np.random.default_rng(seed)
    blocks = rows * (k // 256)
    raw = rng.integers(0, 256, (blocks, BLOCK_BYTES), dtype=np.uint8)
    raw[:, 192:208] = rng.integers(1, 16, (blocks, 16), dtype=np.uint8)
    raw[:, 208:210] = np.frombuffer(np.float16(0.125).tobytes(), dtype=np.uint8)
    return raw.reshape(-1)


def test_q6_k_cpu_decoder_known_packed_values() -> None:
    block = np.zeros(BLOCK_BYTES, dtype=np.uint8)
    block[0] = 0x0F
    block[128] = 0b11100100
    block[192:208] = np.uint8(2)
    block[208:210] = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8)
    decoded = dequantize_q6_k_cpu(block)
    assert decoded[0] == -17.0
    assert decoded[32] == -16.0
    assert decoded[64] == 0.0
    assert decoded[96] == 16.0
    np.testing.assert_allclose(q6_k_gemv_cpu(block, np.ones(256, np.float32), 1, 256), decoded.sum())


def test_q6_k_gpu_fused_gemv_matches_cpu_on_each_live_adapter() -> None:
    adapters = [a for a in WgpuComputeDriver.list_adapters() if a.adapter_type.upper() != "CPU"]
    assert adapters, "SILICON-166 requires live GPU adapter coverage"
    rows, k = 3, 512
    raw = _packed(rows, k)
    x = np.random.default_rng(7).normal(0, 0.2, k).astype(np.float32)
    expected = q6_k_gemv_cpu(raw, x, rows, k)
    exercised = []
    for info in adapters:
        driver = get_wgpu_driver(adapter_index=info.index, prefer_backend=info.backend_type)
        actual = q6_k_gemv(raw, x, rows, k, driver=driver)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=0.03,
                                   err_msg=f"Q6_K mismatch on {info.backend_type}/{info.device}")
        exercised.append(f"{info.backend_type}:{info.device}")
    print("live Q6_K GEMV: " + ", ".join(exercised))


@pytest.mark.parametrize(
    ("packed", "vector", "rows", "k", "match"),
    [
        (np.zeros(210, np.uint8), np.ones(256, np.float32), 0, 256, "rows"),
        (np.zeros(210, np.uint8), np.ones(256, np.float32), 1, 255, "multiple"),
        (np.zeros(209, np.uint8), np.ones(256, np.float32), 1, 256, "expected 210"),
        (np.zeros(210, np.uint8), np.ones(255, np.float32), 1, 256, "expected 256"),
    ],
)
def test_bad_shapes_fail_before_dispatch(packed, vector, rows, k, match) -> None:
    with pytest.raises(ValueError, match=match):
        q6_k_gemv(packed, vector, rows, k)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
