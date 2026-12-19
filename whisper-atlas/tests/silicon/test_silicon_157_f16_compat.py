"""SILICON-157: actual f16 feature negotiation and FP32 fallback execution."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.f16_compat import capabilities, emit_shader, precision_driver
from atlas.silicon.wgpu_driver import get_wgpu_driver

TEMPLATE = """
@group(0) @binding(0) var<storage, read> lhs: array<$FLOAT>;
@group(0) @binding(1) var<storage, read> rhs: array<$FLOAT>;
@group(0) @binding(2) var<storage, read_write> out: array<$FLOAT>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&lhs)) { out[gid.x] = lhs[gid.x] + rhs[gid.x]; }
}
"""


def execute(driver, shader):
    dtype = np.float16 if shader.scalar_type == "f16" else np.float32
    lhs = np.linspace(-1, 3, 130, dtype=dtype)
    rhs = np.linspace(2, -4, 130, dtype=dtype)
    buffers = [driver.create_storage_buffer(lhs), driver.create_storage_buffer(rhs),
               driver.create_empty_storage_buffer(lhs.nbytes)]
    try:
        pipeline = driver.compile_compute(shader.source)
        driver.dispatch(pipeline, buffers, (3, 1, 1))
        result = driver.read_buffer(buffers[2], dtype, lhs.shape)
        np.testing.assert_allclose(result, lhs + rhs, rtol=0, atol=0)
    finally:
        for buffer in buffers:
            buffer.destroy()


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_disabled_feature_uses_and_executes_fp32(vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    support = capabilities(driver)
    assert support.device_enabled is False
    shader = emit_shader(TEMPLATE, driver)
    assert shader.scalar_type == "f32"
    assert "enable f16" not in shader.source
    assert shader.reason
    execute(driver, shader)
    print("live FP32 fallback:", driver.info, shader.reason)


def test_live_f16_negotiation_and_separate_cache():
    default = open_adapter("vulkan", vendor="NVIDIA")
    assert capabilities(default).adapter_supported, "acceptance needs a real f16-capable adapter"
    driver = precision_driver("vulkan", index=default.info.index)
    assert driver is not default
    assert capabilities(driver).device_enabled is True
    assert not capabilities(default).device_enabled
    assert get_wgpu_driver(adapter_index=driver.info.index, required_features=["shader-f16"]) is driver
    shader = emit_shader(TEMPLATE, driver)
    assert shader.source.startswith("enable f16;\n")
    assert shader.scalar_type == "f16"
    execute(driver, shader)
    fp32 = emit_shader(TEMPLATE, driver, prefer_f16=False)
    assert fp32.scalar_type == "f32"
    execute(driver, fp32)
    print("live negotiated FP16:", driver.info)


@pytest.mark.parametrize("template", [
    "no placeholder", "array<$OTHER>", "array<$FLOAT> $OTHER",
    "array<$FLOAT> $", "enable f16;\narray<$FLOAT>",
])
def test_invalid_templates_are_rejected(template):
    with pytest.raises(ValueError):
        emit_shader(template, open_adapter())
