"""SILICON-177: actual single-dispatch residual normalization and both outputs."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.kernels.fused_add_norm_wgsl import fused_add_norm
from atlas.silicon.wgpu.kernels.rmsnorm_wgsl import rms_norm


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_single_gpu_dispatch_matches_unfused_oracle(monkeypatch, vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    rng = np.random.default_rng(177)
    values = rng.normal(size=(3, 7, 131)).astype(np.float32)
    residual = rng.normal(size=values.shape).astype(np.float32)
    weight = rng.normal(size=131).astype(np.float32)
    snapshots = values.copy(), residual.copy()
    dispatch = driver.dispatch
    launches = []

    def record(*args, **kwargs):
        launches.append(args)
        return dispatch(*args, **kwargs)

    monkeypatch.setattr(driver, "dispatch", record)
    actual, summed = fused_add_norm(values, residual, weight, gemma=True, driver=driver)
    assert len(launches) == 1
    expected_sum = values + residual
    np.testing.assert_array_equal(summed, expected_sum)
    wide = expected_sum.astype(np.float64)
    expected = wide / np.sqrt(np.mean(wide * wide, axis=-1, keepdims=True) + 1e-6) * (weight + 1)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(actual, rms_norm(expected_sum, weight, gemma=True, driver=driver),
                               rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(values, snapshots[0])
    np.testing.assert_array_equal(residual, snapshots[1])
    print("live fused residual normalization:", driver.info)


def test_zero_large_cancellation_strided_and_invalid_inputs(caplog):
    driver = open_adapter()
    x = np.array([[1e30, -1e30, 1e30, -1e30]], dtype=np.float32)
    residual = -x
    normalized, summed = fused_add_norm(x, residual, np.ones(4), driver=driver)
    np.testing.assert_array_equal(normalized, np.zeros_like(x))
    np.testing.assert_array_equal(summed, np.zeros_like(x))
    small = np.arange(24, dtype=np.float32).reshape(3, 8)[:, ::2]
    actual, summed = fused_add_norm(small, small, np.ones(4), driver=driver)
    np.testing.assert_array_equal(summed, small * 2)
    np.testing.assert_allclose(actual, rms_norm(summed, np.ones(4), driver=driver), atol=2e-6)
    for residual in (np.zeros((2, 4)), np.full(small.shape, float("nan"))):
        with pytest.raises(ValueError, match="residual"):
            fused_add_norm(small, residual, np.ones(4), driver=driver)
    maximum = np.full((1, 4), np.finfo(np.float32).max, dtype=np.float32)
    with pytest.raises(RuntimeError, match="overflowed"):
        fused_add_norm(maximum, maximum, np.ones(4), driver=driver)
    assert "overflowed FP32" in caplog.text
