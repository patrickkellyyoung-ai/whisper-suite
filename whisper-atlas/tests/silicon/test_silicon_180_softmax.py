"""SILICON-180: stable causal/soft-capped native GPU softmax against float64."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.kernels.softmax_wgsl import softmax


def reference(x, causal=False, offset=0, scale=1, cap=None):
    scores = x.astype(np.float64) * scale
    if cap is not None:
        scores = np.where(np.isneginf(x), -np.inf, cap * np.tanh(scores / cap))
    if causal:
        mask = np.arange(x.shape[-1])[None, :] > np.arange(x.shape[-2])[:, None] + offset
        scores = np.where(mask, -np.inf, scores)
    maximum = np.max(scores, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        exp = np.exp(scores - maximum)
        result = exp / exp.sum(axis=-1, keepdims=True)
    return np.where(np.isneginf(maximum), 0, result)


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_causal_softcap_batched_positions(vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    rng = np.random.default_rng(180)
    logits = rng.normal(size=(2, 3, 7, 131)).astype(np.float32) * 100
    snapshot = logits.copy()
    for causal, offset, cap in ((False, 0, None), (True, 0, None), (True, 5, 30), (False, 0, 50)):
        actual = softmax(logits, causal=causal, causal_offset=offset, softcap=cap, scale=0.125,
                         driver=driver)
        np.testing.assert_allclose(actual, reference(logits, causal, offset, 0.125, cap),
                                   rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(actual.sum(axis=-1), 1, atol=2e-6)
        assert (actual >= 0).all()
    np.testing.assert_array_equal(logits, snapshot)
    print("live causal/soft-capped WGSL softmax:", driver.info)


def test_negative_infinity_empty_masks_and_extreme_scores():
    driver = open_adapter()
    x = np.array([[-np.inf, -np.inf, -np.inf], [-1e30, 1e30, 0]], dtype=np.float32)
    actual = softmax(x, driver=driver)
    np.testing.assert_array_equal(actual[0], [0, 0, 0])
    np.testing.assert_array_equal(actual[1], [0, 1, 0])
    np.testing.assert_allclose(softmax(x, softcap=30, driver=driver), reference(x, cap=30), atol=2e-6)
    zeros = np.zeros((3, 3), dtype=np.float32)
    np.testing.assert_allclose(softmax(zeros, causal=True, driver=driver), reference(zeros, causal=True),
                               atol=2e-6)
    np.testing.assert_array_equal(softmax([2], driver=driver), [1])
    np.testing.assert_allclose(softmax([[2, 3]], scale=0, driver=driver), [[0.5, 0.5]], atol=2e-6)


def test_invalid_inputs_and_numeric_options():
    for logits in ([], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            softmax(logits)
    for kwargs in ({"causal": True}, {"causal_offset": 1}, {"scale": -1}, {"scale": float("inf")},
                   {"softcap": 0}, {"softcap": 1e-100}, {"softcap": True}):
        with pytest.raises(ValueError):
            softmax([1, 2], **kwargs)
    with pytest.raises(ValueError, match="overflow"):
        softmax([np.finfo(np.float32).max], scale=2)
