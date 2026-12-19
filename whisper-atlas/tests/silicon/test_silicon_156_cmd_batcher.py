"""SILICON-156: ordered real GPU stages, readback and validation failures."""
from pathlib import Path
import sys

import numpy as np
import pytest
import wgpu

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.universal_router import _VECTOR_ADD_WGSL
from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.cmd_batcher import CommandBatcher, Readback


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_dependent_stages_in_one_compute_pass(vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    lhs = np.linspace(-2, 8, 131, dtype=np.float32)
    rhs = np.linspace(3, -5, 131, dtype=np.float32)
    extra = np.full(131, 0.25, dtype=np.float32)
    buffers = [driver.create_storage_buffer(lhs), driver.create_storage_buffer(rhs),
               driver.create_storage_buffer(extra), driver.create_empty_storage_buffer(lhs.nbytes),
               driver.create_empty_storage_buffer(lhs.nbytes)]
    try:
        batch = CommandBatcher(driver)
        batch.add(_VECTOR_ADD_WGSL, [buffers[0], buffers[1], buffers[3]], (3, 1, 1))
        batch.add(_VECTOR_ADD_WGSL, [buffers[3], buffers[2], buffers[4]], (3, 1, 1))
        assert batch.pending == 2
        result = batch.submit([Readback(buffers[4], np.float32, lhs.shape)])
        assert result.command_count == 2
        assert result.synchronized is True
        np.testing.assert_array_equal(result.outputs[0], (lhs + rhs) + extra)
        assert batch.pending == 0
        with pytest.raises(ValueError, match="empty"):
            batch.submit()
        print("live dependent batched stages:", driver.info)
    finally:
        for buffer in buffers:
            buffer.destroy()


def test_invalid_grid_empty_batch_and_failed_compile(caplog):
    batch = CommandBatcher(open_adapter())
    with pytest.raises(ValueError, match="empty"):
        batch.submit()
    for groups in ((0, 1, 1), (-1, 1, 1), (True, 1, 1), (10000000, 1, 1), (1, 1)):
        with pytest.raises(ValueError, match="workgroups"):
            batch.add(_VECTOR_ADD_WGSL, [None], groups)
    with pytest.raises(ValueError, match="binding"):
        batch.add(_VECTOR_ADD_WGSL, [], (1, 1, 1))
    with pytest.raises(wgpu.GPUError):
        batch.add("invalid shader", [None], (1, 1, 1))
    assert batch.pending == 0
    assert "compilation failed" in caplog.text


def test_bad_readback_leaves_batch_unsubmitted_and_clear_is_explicit():
    driver = open_adapter()
    lhs = np.array([2, 3], dtype=np.float32)
    buffers = [driver.create_storage_buffer(lhs), driver.create_storage_buffer(lhs),
               driver.create_empty_storage_buffer(lhs.nbytes)]
    try:
        batch = CommandBatcher(driver)
        batch.add(_VECTOR_ADD_WGSL, buffers, (1, 1, 1))
        with pytest.raises(ValueError, match="match"):
            batch.submit([Readback(buffers[-1], np.float32, (100,))])
        assert batch.pending == 1
        result = batch.submit()
        assert result.synchronized is False
        assert result.outputs == ()
        np.testing.assert_array_equal(driver.read_buffer(buffers[-1], np.float32, lhs.shape), [4, 6])
        batch.add(_VECTOR_ADD_WGSL, buffers, (1, 1, 1))
        batch.clear()
        assert batch.pending == 0
    finally:
        for buffer in buffers:
            buffer.destroy()
