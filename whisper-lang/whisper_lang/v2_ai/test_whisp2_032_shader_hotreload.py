import struct

import wgpu

from shader_hotreload import ShaderCompileError, ShaderHotReload, watch_compute_shader


def _wgsl(value):
    return (
        "@group(0) @binding(0) var<storage, read_write> output: array<u32>;\n"
        f"@compute @workgroup_size(1) fn main() {{ output[0] = {value}u; }}\n"
    )


def _dispatch(device, pipeline):
    output = device.create_buffer(size=4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[{"binding": 0, "resource": {"buffer": output, "offset": 0, "size": 4}}],
    )
    encoder = device.create_command_encoder()
    compute = encoder.begin_compute_pass()
    compute.set_pipeline(pipeline)
    compute.set_bind_group(0, group)
    compute.dispatch_workgroups(1)
    compute.end()
    device.queue.submit([encoder.finish()])
    return struct.unpack("<I", device.queue.read_buffer(output))[0]


def test_real_webgpu_dispatch_survives_bad_edit_and_swaps_on_recovery(tmp_path):
    device = wgpu.gpu.request_adapter_sync(power_preference="low-power").request_device_sync()
    file = tmp_path / "compute.wgsl"
    reload = watch_compute_shader(file, device)
    assert reload.poll().error and reload.poll().active is None
    file.write_text(_wgsl(17), encoding="utf-8")
    first = reload.poll()
    assert first.changed and first.revision == 1 and _dispatch(device, first.active) == 17
    assert reload.poll().active is first.active and not reload.poll().changed
    file.write_text("invalid_shader;", encoding="utf-8")
    failure = reload.poll()
    assert failure.error and "invalid_shader" in failure.error
    assert failure.active is first.active and _dispatch(device, failure.active) == 17
    replacement = tmp_path / "replacement.wgsl"
    replacement.write_text(_wgsl(42), encoding="utf-8")
    replacement.replace(file)
    recovered = reload.poll()
    assert recovered.changed and recovered.revision == 2 and not recovered.error
    assert _dispatch(device, recovered.active) == 42


def test_failed_revision_is_attempted_once_and_missing_source_keeps_active(tmp_path):
    file = tmp_path / "compute.wh"
    attempts = []

    def compile_source(source):
        attempts.append(source)
        if source == "broken":
            raise ShaderCompileError("frontend rejected the shader block")
        return int(source)

    reload = ShaderHotReload(file, compile_source)
    file.write_text("3", encoding="utf-8")
    assert reload.poll().active == 3
    file.write_text("broken", encoding="utf-8")
    assert "frontend rejected" in reload.poll().error
    assert reload.poll().active == 3 and attempts == ["3", "broken"]
    reload.poll(force=True)
    assert attempts == ["3", "broken", "broken"]
    file.unlink()
    assert reload.poll().active == 3 and reload.poll().error
