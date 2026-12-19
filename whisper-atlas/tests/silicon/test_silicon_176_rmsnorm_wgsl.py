"""SILICON-176: native RMSNorm/GQA against independent float64 references."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.kernels.rmsnorm_wgsl import qk_rms_norm, rms_norm


def reference(x, weight, eps=1e-6, gemma=False):
    array = np.asarray(x, dtype=np.float64)
    return array / np.sqrt(np.mean(array * array, axis=-1, keepdims=True) + eps) * (weight + float(gemma))


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_rmsnorm_gemma_and_gqa(vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    rng = np.random.default_rng(176)
    x = rng.normal(size=(3, 7, 131)).astype(np.float32)
    weight = rng.normal(size=131).astype(np.float32)
    original = x.copy()
    for gemma in (False, True):
        actual = rms_norm(x, weight, gemma=gemma, driver=driver)
        np.testing.assert_allclose(actual, reference(x, weight, gemma=gemma), rtol=2e-5, atol=2e-6)
    q = rng.normal(size=(2, 8, 7, 131)).astype(np.float32)
    k = rng.normal(size=(2, 2, 13, 131)).astype(np.float32)
    q_out, k_out = qk_rms_norm(q, k, weight, weight, driver=driver)
    np.testing.assert_allclose(q_out, reference(q, weight), rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(k_out, reference(k, weight), rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(x, original)
    print("live stable RMSNorm/GQA:", driver.info)


@pytest.mark.parametrize("width", [1, 31, 64, 65, 1025])
def test_zero_extreme_and_strided_inputs(width):
    driver = open_adapter()
    zero = np.zeros((2, width), dtype=np.float32)
    weight = np.ones(width, dtype=np.float32)
    np.testing.assert_array_equal(rms_norm(zero, weight, driver=driver), zero)
    large = np.linspace(-1e30, 1e30, width, dtype=np.float32).reshape(1, width)
    actual = rms_norm(large, weight, driver=driver)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, reference(large, weight), rtol=2e-5, atol=2e-6)
    strided = np.arange(width * 4, dtype=np.float32).reshape(2, width * 2)[:, ::2]
    np.testing.assert_allclose(rms_norm(strided, weight, driver=driver), reference(strided, weight),
                               rtol=2e-5, atol=2e-6)


def test_invalid_values_shapes_and_epsilon():
    for values, weight in (([], []), ([1, 2], [1]), ([float("nan")], [1]), ([1], [float("inf")])):
        with pytest.raises(ValueError):
            rms_norm(values, weight)
    for epsilon in (0, -1, float("nan"), float("inf"), 1e-100, True):
        with pytest.raises(ValueError, match="eps"):
            rms_norm([1], [1], eps=epsilon)
    with pytest.raises(ValueError, match="head"):
        qk_rms_norm([[1]], [[1, 2]], [1], [1, 1])
