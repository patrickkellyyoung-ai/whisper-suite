"""WebGPU adapter parity tests for SILICON-182 tiled attention prefill."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402
from atlas.silicon.wgpu.kernels.flash_prefill_wgsl import (  # noqa: E402
    FLASH_PREFILL_WGSL, flash_prefill_wgsl,
)


def _reference(q: np.ndarray, k: np.ndarray, v: np.ndarray,
               causal: bool, window: int) -> np.ndarray:
    batch, q_heads, q_len, dim = q.shape
    kv_heads, kv_len = k.shape[1], k.shape[2]
    heads_per_kv = q_heads // kv_heads
    result = np.empty_like(q)
    scale = dim ** -0.5
    for b in range(batch):
        for head in range(q_heads):
            kh = head // heads_per_kv
            for qi in range(q_len):
                end = kv_len - q_len + qi if causal else kv_len - 1
                start = max(0, end - window + 1) if window else 0
                scores = k[b, kh, start:end + 1] @ q[b, head, qi] * scale
                prob = np.exp(scores - scores.max())
                prob /= prob.sum()
                result[b, head, qi] = prob @ v[b, kh, start:end + 1]
    return result


@pytest.fixture(scope="module")
def adapters():
    return WgpuComputeDriver.list_adapters()


@pytest.mark.parametrize("causal,window", [(True, 0), (True, 2), (False, 3)])
def test_prefill_matches_numpy_on_each_adapter(adapters, causal: bool, window: int):
    if not adapters:
        pytest.skip("no WebGPU adapters available")
    for adapter in adapters:
        rng = np.random.default_rng(1820 + adapter.index + window)
        q = rng.normal(size=(1, 4, 4, 16)).astype(np.float32)
        k = rng.normal(size=(1, 2, 7, 16)).astype(np.float32)
        v = rng.normal(size=(1, 2, 7, 16)).astype(np.float32)
        actual = flash_prefill_wgsl(q, k, v, causal=causal, sliding_window=window,
                                    adapter_index=adapter.index)
        expected = _reference(q, k, v, causal, window)
        error = float(np.max(np.abs(actual - expected)))
        print(f"[WGSL PREFILL PASS] {adapter.device}/{adapter.backend_type} "
              f"causal={causal} window={window} max_diff={error:.2e}")
        assert np.allclose(actual, expected, atol=3e-5, rtol=3e-5), error


def test_gqa_mqa_and_validation():
    q = np.zeros((1, 3, 2, 8), dtype=np.float32)
    k = np.zeros((1, 2, 2, 8), dtype=np.float32)
    with pytest.raises(ValueError, match="divisible"):
        flash_prefill_wgsl(q, k, k)
    with pytest.raises(ValueError, match="kv_len >= q_len"):
        flash_prefill_wgsl(np.zeros((1, 2, 3, 8), np.float32),
                           np.zeros((1, 1, 2, 8), np.float32),
                           np.zeros((1, 1, 2, 8), np.float32))
    with pytest.raises(TypeError, match="float32"):
        flash_prefill_wgsl(q.astype(np.float16), np.zeros((1, 1, 2, 8), np.float32),
                           np.zeros((1, 1, 2, 8), np.float32))


def test_shader_streams_tiles_with_online_softmax():
    assert "tile = tile + 16u" in FLASH_PREFILL_WGSL
    assert "state[1] = alpha * state[1] + beta" in FLASH_PREFILL_WGSL
    assert "alpha * acc + beta * values[vbase + lane]" in FLASH_PREFILL_WGSL
    assert "score_matrix" not in FLASH_PREFILL_WGSL
    assert "llama" not in FLASH_PREFILL_WGSL.lower()


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-182 PASS: tiled cross-GPU WGSL prefill attention")
    print("SILICON182_FLASH_PREFILL_WGSL_OK")


if __name__ == "__main__":
    main()
