"""Live WebGPU checks for packed IQ4_NL fused lookup-GEMV."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.ref_dequant import dequantize_iq4_nl  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402
from atlas.silicon.wgpu.kernels.iq4_nl_wgsl import (  # noqa: E402
    BLOCK_BYTES, IQ4_NL_GEMV_WGSL, iq4_nl_gemv_wgsl,
)


def _fixture(rows: int = 5, k: int = 96, seed: int = 169):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size=rows * (k // 32) * BLOCK_BYTES, dtype=np.uint8)
    for block in range(rows * (k // 32)):
        raw[block * BLOCK_BYTES:block * BLOCK_BYTES + 2] = np.frombuffer(
            np.float16(.002 * (block % 5 + 1)).tobytes(), dtype=np.uint8)
    x = rng.normal(0, .02, size=k).astype(np.float32)
    return raw, x


def _reference(raw: np.ndarray, x: np.ndarray, rows: int, k: int) -> np.ndarray:
    row_bytes = (k // 32) * BLOCK_BYTES
    return np.asarray([
        np.dot(np.asarray(dequantize_iq4_nl(raw[row * row_bytes:(row + 1) * row_bytes].tobytes()), np.float32), x)
        for row in range(rows)
    ], dtype=np.float32)


@pytest.fixture(scope="module")
def adapters():
    return WgpuComputeDriver.list_adapters()


@pytest.mark.parametrize("shape", [(1, 32), (5, 96), (3, 256)])
def test_iq4_nl_fused_gemv_matches_cpu_oracle_on_all_adapters(adapters, shape):
    if not adapters:
        pytest.skip("no WebGPU adapter is available")
    rows, k = shape
    for adapter in adapters:
        raw, x = _fixture(rows, k, seed=169 + adapter.index)
        actual = iq4_nl_gemv_wgsl(raw, x, rows, k, adapter_index=adapter.index)
        expected = _reference(raw, x, rows, k)
        error = float(np.max(np.abs(actual - expected)))
        print(f"[IQ4_NL WGSL PASS] {adapter.device}/{adapter.backend_type} ({rows},{k}) max_diff={error:.2e}")
        assert np.allclose(actual, expected, atol=2e-4, rtol=2e-5), error


def test_rejects_invalid_packed_shapes_and_values():
    raw, x = _fixture(rows=1, k=32)
    with pytest.raises(ValueError, match="multiple of 32"):
        iq4_nl_gemv_wgsl(raw, x[:31], 1, 31)
    with pytest.raises(ValueError, match="exactly"):
        iq4_nl_gemv_wgsl(raw[:-1], x, 1, 32)
    bad = x.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        iq4_nl_gemv_wgsl(raw, bad, 1, 32)


def test_shader_uses_lookup_table_and_fused_packed_byte_loads():
    assert "IQ4_NL[code]" in IQ4_NL_GEMV_WGSL
    assert "fn load_byte" in IQ4_NL_GEMV_WGSL
    assert "dequantized_weights" not in IQ4_NL_GEMV_WGSL
    assert "llama" not in IQ4_NL_GEMV_WGSL.lower()


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-169 PASS: IQ4_NL lookup-table WGSL GEMV")
    print("SILICON169_IQ4_NL_WGSL_OK")


if __name__ == "__main__":
    main()
