"""SILICON-179: fused WGSL activations against real PyTorch CPU references."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as functional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.kernels.swiglu_wgsl import geglu, swiglu


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_fused_activation_matches_cpu_reference(vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    rng = np.random.default_rng(179)
    gate = rng.normal(size=(3, 7, 131)).astype(np.float32)
    up = rng.normal(size=gate.shape).astype(np.float32)
    snapshot = gate.copy()
    reference = functional.silu(torch.from_numpy(gate)) * torch.from_numpy(up)
    np.testing.assert_allclose(swiglu(gate, up, driver=driver), reference.numpy(), rtol=2e-5, atol=2e-6)
    for approximate in ("none", "tanh"):
        reference = functional.gelu(torch.from_numpy(gate), approximate=approximate) * torch.from_numpy(up)
        np.testing.assert_allclose(geglu(gate, up, approximate=approximate, driver=driver),
                                   reference.numpy(), rtol=2e-5, atol=3e-6)
    np.testing.assert_array_equal(gate, snapshot)
    print("live fused WGSL activations:", driver.info)


def test_extreme_values_dense_erf_domain_and_noncontiguous_inputs():
    driver = open_adapter()
    gate = np.concatenate([np.linspace(-10, 10, 1001, dtype=np.float32),
                           np.array([-1000, -100, 0, 100, 1000], dtype=np.float32)])
    up = np.ones(gate.shape, dtype=np.float32)
    for kernel, reference in (
        (swiglu, functional.silu(torch.from_numpy(gate))),
        (geglu, functional.gelu(torch.from_numpy(gate))),
    ):
        actual = kernel(gate, up, driver=driver)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, reference.numpy(), rtol=2e-5, atol=3e-6)
    strided = gate[::2]
    np.testing.assert_allclose(swiglu(strided, up[::2], driver=driver),
                               functional.silu(torch.from_numpy(strided.copy())).numpy(),
                               rtol=2e-5, atol=2e-6)


def test_invalid_shapes_values_and_approximation():
    for gate, up in (([1], [1, 2]), ([], []), ([float("nan")], [1]), ([1], [float("inf")])):
        with pytest.raises(ValueError):
            swiglu(gate, up)
    with pytest.raises(ValueError, match="approximate"):
        geglu([1], [1], approximate="invalid")
