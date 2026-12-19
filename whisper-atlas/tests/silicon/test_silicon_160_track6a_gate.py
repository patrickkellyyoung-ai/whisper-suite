"""Track 6A gate: live cross-module integration, not availability-only checks."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.universal_router import _VECTOR_ADD_WGSL
from atlas.silicon.wgpu.adapters import open_adapter, select_adapter
from atlas.silicon.wgpu.bench_wgpu import benchmark_driver
from atlas.silicon.wgpu.buffer_arena import BufferArena
from atlas.silicon.wgpu.cmd_batcher import CommandBatcher
from atlas.silicon.wgpu.f16_compat import emit_shader, precision_driver
from atlas.silicon.wgpu.multi_adapter import MultiAdapterExecutor
from atlas.silicon.wgpu.oom_guard import WgpuOOMGuard, WgpuUnavailable
from atlas.silicon.wgpu.shader_cache import ShaderCache, ShaderCacheError
from atlas.silicon.wgpu.workgroup_tuner import tune_workgroups


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
def test_adapter_cache_precision_tuner_arena_batch_readback_gate(tmp_path, vendor):
    driver = open_adapter("vulkan", vendor=vendor, allow_cpu=False)
    lhs = np.linspace(-2, 8, 511, dtype=np.float32)
    rhs = np.linspace(3, -5, 511, dtype=np.float32)
    shader = emit_shader(_VECTOR_ADD_WGSL.replace("f32", "$FLOAT"), driver, prefer_f16=False)
    cache = ShaderCache(tmp_path / vendor)
    cold = cache.compile(driver, shader.source)
    assert cold.disk_hit is False
    assert cache.compile(driver, shader.source).disk_hit is True
    with BufferArena(driver, budget_bytes=16384, staging_bytes=128) as arena:
        a, b, intermediate, out = [arena.allocate(lhs.nbytes) for _ in range(4)]
        arena.upload(a, lhs)
        arena.upload(b, rhs)
        tuning_template = shader.source.replace("@workgroup_size(64)", "@workgroup_size($WORKGROUP_SIZE)")
        report = tune_workgroups(
            driver, {"plain": tuning_template}, [a.buffer, b.buffer, intermediate.buffer], lhs.size,
            lhs + rhs, candidates=[32, 64, 128], repeats=2,
        )
        assert len(report.trials) == 3
        source = tuning_template.replace("$WORKGROUP_SIZE", str(report.best.workgroup_size))
        groups = ((lhs.size + report.best.workgroup_size - 1) // report.best.workgroup_size, 1, 1)
        batch = CommandBatcher(driver)
        batch.add(source, [a.buffer, b.buffer, intermediate.buffer], groups)
        batch.add(source, [intermediate.buffer, a.buffer, out.buffer], groups)
        assert batch.submit().command_count == 2
        actual = arena.read_async(out, np.float32, lhs.shape).result(timeout=30)
        np.testing.assert_array_equal(actual, (lhs + rhs) + lhs)
        guarded = WgpuOOMGuard(device_name=driver.info.device, max_bytes=lhs.nbytes,
                               cpu_fallback=lambda: (lhs + rhs) + lhs)
        np.testing.assert_array_equal(guarded.run(lambda: arena.read(out, np.float32, lhs.shape)), actual)
        with pytest.raises(WgpuUnavailable, match="budget"):
            guarded.reserve(lhs.nbytes + 1)
        guarded.notify_device_lost("host disabled this provider for the fallback acceptance case")
        np.testing.assert_array_equal(guarded.run(lambda: pytest.fail("disabled provider must not run")), actual)
    print("Track 6A live integrated gate:", driver.info, report.best)


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
def test_live_benchmark_outputs_against_complete_independent_oracle(monkeypatch, vendor):
    driver = open_adapter("vulkan", vendor=vendor)
    observed = []
    read = driver.read_buffer

    def collect(*args, **kwargs):
        result = read(*args, **kwargs)
        observed.append(result.copy())
        return result

    monkeypatch.setattr(driver, "read_buffer", collect)
    report = benchmark_driver(driver, elements=1024, repeats=2, fma_iterations=16)
    rng = np.random.default_rng(0xA71A5)
    lhs = rng.standard_normal(1024, dtype=np.float32)
    rhs = rng.standard_normal(1024, dtype=np.float32)
    assert len(observed) == 4
    for output in observed[:2]:
        np.testing.assert_allclose(output, lhs + rhs, rtol=0, atol=1e-6)
    expected = lhs.copy()
    for _ in range(16):
        expected = (expected * np.float32(1.0000001) + np.float32(0.0000001)).astype(np.float32)
    for output in observed[2:]:
        np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-6)
    assert report["effective_gb_s"] > 0
    assert report["effective_tflops"] > 0
    assert report["bandwidth_seconds"] > 0
    assert report["fp32_seconds"] > 0
    print("Track 6A measured live benchmark:", report)


def test_multi_vendor_sharding_reconstructs_cpu_oracle():
    indices = [select_adapter("vulkan", vendor=vendor).index for vendor in ("NVIDIA", "Intel")]
    executor = MultiAdapterExecutor(indices, backend="vulkan", weights=[2, 1])
    rng = np.random.default_rng(160)
    lhs = rng.normal(size=1031).astype(np.float32)
    rhs = rng.normal(size=1031).astype(np.float32)
    actual = executor.vector_add(lhs, rhs)
    np.testing.assert_array_equal(actual, lhs + rhs)
    assert len({driver.info.vendor for driver in executor.drivers}) == 2


def test_negotiated_f16_native_pipeline_and_cache_failure_gate(tmp_path):
    driver = precision_driver("vulkan", vendor="NVIDIA")
    shader = emit_shader(_VECTOR_ADD_WGSL.replace("f32", "$FLOAT"), driver)
    assert shader.scalar_type == "f16", "requires real negotiated FP16 support"
    lhs = np.linspace(-1, 1, 130, dtype=np.float16)
    rhs = np.linspace(2, -3, 130, dtype=np.float16)
    buffers = [driver.create_storage_buffer(lhs), driver.create_storage_buffer(rhs),
               driver.create_empty_storage_buffer(lhs.nbytes)]
    try:
        compiled = ShaderCache(tmp_path).compile(driver, shader.source)
        driver.dispatch(compiled.pipeline, buffers, (3, 1, 1))
        np.testing.assert_array_equal(driver.read_buffer(buffers[-1], np.float16, lhs.shape), lhs + rhs)
        with pytest.raises(ShaderCacheError, match="validation failed"):
            ShaderCache(tmp_path).compile(driver, "this is not WGSL")
    finally:
        for buffer in buffers:
            buffer.destroy()


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_160_TRACK6A_GATE_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
