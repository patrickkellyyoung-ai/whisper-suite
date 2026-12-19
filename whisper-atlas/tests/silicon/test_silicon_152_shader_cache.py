"""SILICON-152: native shader validation, persistent records and real dispatch."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.universal_router import _VECTOR_ADD_WGSL
from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.shader_cache import ShaderCache, ShaderCacheError
from atlas.silicon.wgpu_driver import WgpuComputeDriver


@pytest.mark.parametrize("backend,target", [("vulkan", "SPIR-V"), ("dx12", "DXIL")])
@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
def test_disk_record_and_new_driver_native_execution(tmp_path, backend, target, vendor):
    driver = open_adapter(backend, vendor=vendor)
    cache = ShaderCache(tmp_path)
    cold = cache.compile(driver, _VECTOR_ADD_WGSL)
    assert cold.disk_hit is False
    assert cold.native_target == target
    fresh = WgpuComputeDriver(adapter_index=driver.info.index)
    warm = ShaderCache(tmp_path).compile(fresh, _VECTOR_ADD_WGSL)
    assert warm.disk_hit is True
    assert warm.key == cold.key
    assert warm.pipeline is not cold.pipeline
    lhs = np.array([1, -7, 3.5, 0, 9], dtype=np.float32)
    rhs = np.array([2, 8, -0.5, 10, -9], dtype=np.float32)
    buffers = [fresh.create_storage_buffer(lhs), fresh.create_storage_buffer(rhs),
               fresh.create_empty_storage_buffer(lhs.nbytes)]
    try:
        fresh.dispatch(warm.pipeline, buffers, (1, 1, 1))
        np.testing.assert_array_equal(fresh.read_buffer(buffers[2], np.float32, lhs.shape), lhs + rhs)
    finally:
        for buffer in buffers:
            buffer.destroy()
        fresh.device.destroy()
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert not list(tmp_path.glob("*.pending"))
    print("live native target:", target, vendor, "disk hit:", warm.disk_hit)


def test_source_and_native_environment_change_key(tmp_path):
    cache = ShaderCache(tmp_path)
    vulkan = open_adapter("vulkan", vendor="NVIDIA")
    dx12 = open_adapter("dx12", vendor="NVIDIA")
    first = cache.compile(vulkan, _VECTOR_ADD_WGSL)
    second = cache.compile(dx12, _VECTOR_ADD_WGSL)
    third = cache.compile(vulkan, _VECTOR_ADD_WGSL + "\n// changed source\n")
    assert len({first.key, second.key, third.key}) == 3


def test_invalid_shader_logs_native_diagnostics_and_never_caches(tmp_path, caplog):
    cache = ShaderCache(tmp_path)
    with pytest.raises(ShaderCacheError, match="SPIR-V validation failed"):
        cache.compile(open_adapter(), "@compute @workgroup_size(1) fn main() { not_valid! }")
    assert "validation failed" in caplog.text
    assert not list(tmp_path.iterdir())


def test_corrupt_record_fails_closed(tmp_path, caplog):
    driver = open_adapter()
    cache = ShaderCache(tmp_path)
    result = cache.compile(driver, _VECTOR_ADD_WGSL)
    result.path.write_text("{}", encoding="utf-8")
    with pytest.raises(ShaderCacheError, match="identity mismatch"):
        cache.compile(driver, _VECTOR_ADD_WGSL)
    assert "identity mismatch" in caplog.text
    result.path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ShaderCacheError, match="corrupt"):
        cache.compile(driver, _VECTOR_ADD_WGSL)
    assert "Corrupt shader cache" in caplog.text


@pytest.mark.parametrize("source,entry", [("", "main"), (_VECTOR_ADD_WGSL, "../main")])
def test_invalid_requests(tmp_path, source, entry):
    with pytest.raises(ValueError):
        ShaderCache(tmp_path).compile(open_adapter(), source, entry)
