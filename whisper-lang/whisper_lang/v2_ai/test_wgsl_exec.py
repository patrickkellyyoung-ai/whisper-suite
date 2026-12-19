"""Run embedded Whisper compute shaders on both NVIDIA RTX and Intel GPUs."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest
import wgpu

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.v2_ai.wgsl_codegen import compile_shader, extract_shader
from whisper_lang.v2_ai.wgsl_validator import WGSLValidationError


_COMPUTE = """
shader wgsl {
    struct Grid { width: u32, height: u32, scale: u32, bias: u32 }
    @group(0) @binding(0) var<uniform> grid: Grid;
    @group(1) @binding(2) var<storage, read> source: array<u32>;
    @group(1) @binding(3) var<storage, read_write> destination: array<u32>;

    @compute @workgroup_size(2, 2)
    fn transform(@builtin(global_invocation_id) id: vec3u) {
        if (id.x >= grid.width || id.y >= grid.height) { return; }
        let index = id.y * grid.width + id.x;
        destination[index] = source[index] * grid.scale + id.y * grid.bias + id.x;
    }
}
"""


@pytest.fixture(scope="module", params=("NVIDIA RTX", "Intel"))
def device(request):
    family = request.param
    adapters = [
        adapter for adapter in wgpu.gpu.enumerate_adapters_sync()
        if adapter.info["adapter_type"] in ("IntegratedGPU", "DiscreteGPU")
        and (
            ("nvidia" in adapter.info["vendor"].lower() and "rtx" in adapter.info["device"].lower())
            if family == "NVIDIA RTX" else "intel" in adapter.info["vendor"].lower()
        )
    ]
    if not adapters:
        pytest.fail(f"{family} hardware adapter is required for this cross-vendor suite")
    adapter = min(adapters, key=lambda a: a.info["backend_type"] != "Vulkan")
    print(f"{family}: {adapter.info['device']} ({adapter.info['backend_type']})")
    return adapter.request_device_sync()


def test_real_dispatch_reads_subrange_and_writes_two_dimensional_grid(device):
    executable = compile_shader(device, extract_shader(_COMPUTE), entry_point="transform")
    width, height, scale, bias = 5, 3, 7, 11
    values = tuple(range(1, width * height + 1))
    payload = struct.pack(f"<{len(values)}I", *values)
    offset = device.limits["min-storage-buffer-offset-alignment"]
    src = device.create_buffer_with_data(
        data=b"\xFF" * offset + payload, usage=wgpu.BufferUsage.STORAGE,
    )
    grid = device.create_buffer_with_data(
        data=struct.pack("<4I", width, height, scale, bias), usage=wgpu.BufferUsage.UNIFORM,
    )
    out = device.create_buffer(size=len(payload), usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    executable.dispatch((3, 2, 1), bindings={
        0: [{"binding": 0, "resource": {"buffer": grid}}],
        1: [
            {"binding": 2, "resource": {"buffer": src, "offset": offset, "size": len(payload)}},
            {"binding": 3, "resource": {"buffer": out}},
        ],
    })
    expected = tuple(value * scale + (i // width) * bias + (i % width) for i, value in enumerate(values))
    assert struct.unpack(f"<{len(values)}I", device.queue.read_buffer(out)) == expected


def test_compiler_rejects_duplicate_bindings_and_invalid_workgroup(device):
    alias = _COMPUTE.replace("@binding(3)", "@binding(2)")
    with pytest.raises(WGSLValidationError, match=r"(?is)binding"):
        compile_shader(device, extract_shader(alias), entry_point="transform")
    limit = device.limits["max-compute-workgroup-size-x"]
    invalid = _COMPUTE.replace("@workgroup_size(2, 2)", f"@workgroup_size({limit + 1})")
    with pytest.raises(WGSLValidationError, match=r"(?is)workgroup"):
        compile_shader(device, extract_shader(invalid), entry_point="transform")


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-v", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-028-R2 RTX AND INTEL WGSL PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
