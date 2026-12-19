import struct

import pytest
import wgpu

from whisper_lang.v2_ai.shader_hotreload import watch_compute_shader
from whisper_lang.v2_ai.wgsl_codegen import compile_shader, extract_shader, extract_wgsl_for_reload


SOURCE = """
fn host() { return 7 }
shader wgsl {
    @compute @workgroup_size(1) fn empty() {}
}
shader wgsl {
    @group(0) @binding(0) var<storage, read> source: array<u32>;
    @group(0) @binding(1) var<storage, read_write> output: array<u32>;
    @compute @workgroup_size(2) fn affine(@builtin(global_invocation_id) id: vec3u) {
        if (id.x < arrayLength(&output)) {
            output[id.x] = 3u * source[id.x] + 1u;
        }
    }
}
"""


@pytest.fixture(scope="module")
def device():
    return wgpu.gpu.request_adapter_sync(power_preference="low-power").request_device_sync()


def test_compiled_whisper_block_dispatches_over_gpu_buffers(device):
    executable = compile_shader(device, extract_shader(SOURCE, index=1), entry_point="affine")
    src = device.create_buffer_with_data(
        data=struct.pack("<3I", 3, 9, 2), usage=wgpu.BufferUsage.STORAGE,
    )
    out = device.create_buffer(size=12, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    bindings = {0: [{"binding": 0, "resource": {"buffer": src}},
                    {"binding": 1, "resource": {"buffer": out}}]}
    executable.dispatch((2, 1, 1), bindings=bindings)
    assert struct.unpack("<3I", device.queue.read_buffer(out)) == (10, 28, 7)
    limit = device.limits["max-compute-workgroups-per-dimension"]
    with pytest.raises(ValueError, match="workgroups must be three integers"):
        executable.dispatch((limit + 1, 1, 1), bindings=bindings)


def test_hot_reload_extracts_real_whisper_block_and_rejects_missing_block(device, tmp_path):
    path = tmp_path / "compute.wh"
    path.write_text(SOURCE, encoding="utf-8")
    with pytest.raises(ValueError, match="outside the module's 2 WGSL blocks"):
        extract_shader(SOURCE, index=2)
    watcher = watch_compute_shader(path, device, entry_point="empty",
                                   extract_wgsl=extract_wgsl_for_reload)
    first = watcher.poll()
    assert first.changed and first.active is not None
    path.write_text("shader wgsl {", encoding="utf-8")
    invalid = watcher.poll()
    assert "Unterminated WGSL shader block" in invalid.error
    assert invalid.active is first.active
    path.write_text(SOURCE.replace("fn empty() {}", "fn empty() { let n = 1u; }"), encoding="utf-8")
    next_revision = watcher.poll()
    assert next_revision.changed and next_revision.revision == first.revision + 1
    assert next_revision.active is not first.active
