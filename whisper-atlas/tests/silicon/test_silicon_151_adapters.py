"""SILICON-151: hardware adapter constraints and real vendor-specific WGSL."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import (
    AdapterUnavailable, enumerate_adapters, open_adapter, select_adapter,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver
from atlas.silicon.universal_router import _VECTOR_ADD_WGSL


def test_enumeration_matches_live_driver():
    actual = tuple(WgpuComputeDriver.list_adapters())
    assert actual, "real adapters required"
    assert enumerate_adapters() == actual
    assert len({item.index for item in actual}) == len(actual)


@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
def test_vendor_backend_constraints_execute_wgsl(backend, vendor):
    chosen = select_adapter(backend, vendor=vendor, allow_cpu=False)
    driver = open_adapter(backend, index=chosen.index, vendor=vendor, allow_cpu=False)
    assert driver.info == chosen
    expected_api = "Vulkan" if backend == "vulkan" else "D3D12"
    assert driver.info.backend_type == expected_api
    assert vendor.casefold() in driver.info.device.casefold()
    lhs = np.linspace(-2, 5, 129, dtype=np.float32)
    rhs = np.linspace(3, -8, 129, dtype=np.float32)
    pipeline = driver.compile_compute(_VECTOR_ADD_WGSL)
    buffers = [driver.create_storage_buffer(lhs), driver.create_storage_buffer(rhs),
               driver.create_empty_storage_buffer(lhs.nbytes)]
    driver.dispatch(pipeline, buffers, (3, 1, 1))
    np.testing.assert_allclose(driver.read_buffer(buffers[2], np.float32, lhs.shape), lhs + rhs,
                               rtol=0, atol=1e-6)
    for buffer in buffers:
        buffer.destroy()
    print(f"live WGSL: {driver.info}")


def test_auto_is_deterministic_and_never_ignores_constraints():
    first = select_adapter()
    assert select_adapter() == first
    assert first.adapter_type != "CPU"
    assert first.backend_type == "Vulkan"
    with pytest.raises(AdapterUnavailable, match="unavailable"):
        select_adapter("dx12", index=first.index)
    with pytest.raises(AdapterUnavailable, match="unavailable"):
        select_adapter(vendor="vendor-does-not-exist")
    with pytest.raises(AdapterUnavailable, match="unavailable"):
        select_adapter(index=1000000)
    for item in enumerate_adapters():
        if item.adapter_type == "CPU":
            assert select_adapter(index=item.index) == item
            with pytest.raises(AdapterUnavailable, match="unavailable"):
                select_adapter(index=item.index, allow_cpu=False)


@pytest.mark.parametrize("kwargs", [
    {"backend": "hip"}, {"index": -1}, {"index": True}, {"index": 1.5}, {"vendor": " "},
])
def test_invalid_constraints(kwargs):
    with pytest.raises(ValueError):
        select_adapter(**kwargs)
