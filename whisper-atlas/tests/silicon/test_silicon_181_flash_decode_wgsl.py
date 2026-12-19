"""Accuracy and validation tests for WGSL FlashAttention decode."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver
from atlas.silicon.wgpu.kernels.flash_decode_wgsl import (
    FLASH_DECODE_WGSL, flash_decode, flash_decode_reference,
)


def vulkan_adapters() -> list[object]:
    return [info for info in WgpuComputeDriver.list_adapters()
            if info.backend_type.casefold() == "vulkan"]


@pytest.mark.parametrize("kv_heads,window", [(2, 0), (1, 5), (4, 3)])
def test_gqa_mqa_and_mha_decode_match_reference_on_vulkan(kv_heads: int, window: int) -> None:
    adapters = vulkan_adapters()
    if not adapters:
        pytest.skip("Vulkan adapter unavailable")
    rng = np.random.default_rng(181000 + kv_heads + window)
    batch, heads, seq, dim = 2, 4, 9, 32
    q = rng.normal(0, 0.3, (batch, heads, dim)).astype(np.float32)
    k = rng.normal(0, 0.3, (batch, kv_heads, seq, dim)).astype(np.float32)
    v = rng.normal(0, 0.3, (batch, kv_heads, seq, dim)).astype(np.float32)
    expected = flash_decode_reference(q, k, v, sliding_window=window)
    for info in adapters:
        driver = WgpuComputeDriver(adapter_index=info.index, prefer_backend="Vulkan")
        actual = flash_decode(q, k, v, sliding_window=window, driver=driver)
        error = float(np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5,
                                   err_msg=f"{info.device} GQA({heads}/{kv_heads}) window={window}")
        assert actual.shape == (batch, heads, dim) and np.isfinite(actual).all()
        print(f"[SILICON-181 PASS] {info.device} Vulkan kv_heads={kv_heads} "
              f"window={window} max_abs_diff={error:.3e}")


def test_reference_matches_explicit_softmax_and_rejects_bad_inputs() -> None:
    q = np.ones((1, 2, 4), np.float32)
    k = np.zeros((1, 1, 2, 4), np.float32)
    v = np.array([[[[1, 2, 3, 4], [5, 6, 7, 8]]]], dtype=np.float32)
    expected = np.broadcast_to(np.array([3, 4, 5, 6], np.float32), (1, 2, 4))
    np.testing.assert_allclose(flash_decode_reference(q, k, v), expected)
    with pytest.raises(ValueError, match="divisible"):
        flash_decode_reference(np.zeros((1, 3, 4)), np.zeros((1, 2, 2, 4)), np.zeros((1, 2, 2, 4)))
    with pytest.raises(ValueError, match="sliding_window"):
        flash_decode_reference(q, k, v, sliding_window=-1)
    with pytest.raises(ValueError, match="finite"):
        flash_decode_reference(q, k, v * np.nan)


def test_shader_uses_online_softmax_and_gqa_head_mapping() -> None:
    assert "state[1] = alpha * state[1] + beta" in FLASH_DECODE_WGSL
    assert "accumulator = state[2] * accumulator + partial[0] * value" in FLASH_DECODE_WGSL
    assert "let hkv = hq / group_size" in FLASH_DECODE_WGSL
    assert "probability_matrix" not in FLASH_DECODE_WGSL


def main() -> int:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-181 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
