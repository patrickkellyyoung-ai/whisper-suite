import pytest
import wgpu

from wgsl_validator import WGSLValidationError, validate_compute_block


@pytest.fixture(scope="module")
def device():
    adapter = wgpu.gpu.request_adapter_sync(power_preference="low-power")
    return adapter.request_device_sync()


def test_host_binding_must_match_wgsl_compute_entry(device):
    wgsl = (
        "@group(0) @binding(1) var<storage, read_write> data: array<u32>;\n"
        "@compute @workgroup_size(1) fn main() { data[0] = 123u; }"
    )
    storage = {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": "storage"}}
    automatic = validate_compute_block(device, wgsl)
    explicit = validate_compute_block(device, wgsl, bindings=[[storage]])
    assert automatic.get_bind_group_layout(0) and explicit.get_bind_group_layout(0)
    with pytest.raises(WGSLValidationError, match=r"(?is)compute entry point:.*binding"):
        validate_compute_block(device, wgsl, bindings=[[{**storage, "binding": 2}]])
    with pytest.raises(WGSLValidationError, match=r"(?is)host binding layout:.*binding"):
        validate_compute_block(device, wgsl, bindings=[[storage, storage]])


def test_workgroup_checks_real_device_limits_and_rejects_unchecked_overrides(device):
    wgsl = "@id(1) override SIZE: u32 = 1u; @compute @workgroup_size(SIZE) fn main() {}"
    with pytest.raises(WGSLValidationError, match="workgroup size: use fixed integer literals"):
        validate_compute_block(device, wgsl, constants={"1": 8})
    assert validate_compute_block(device, "@compute @workgroup_size(8, 2, 1) fn main() {}")
    too_large = device.limits["max-compute-workgroup-size-x"] + 1
    with pytest.raises(WGSLValidationError, match=r"(?is)compute entry point:.*workgroup"):
        validate_compute_block(device, f"@compute @workgroup_size({too_large}) fn main() {{}}")


def test_native_parser_handles_comments_and_rejects_non_compute_entry(device):
    wgsl = """
        /* @group(0) /* // nested comment */ @workgroup_size(BOGUS) */
        @vertex fn vertex() -> @builtin(position) vec4f { return vec4f(0.0); }
        @compute @workgroup_size(1, 2, 1) fn execute() {}
    """
    assert validate_compute_block(device, wgsl, entry_point="execute")
    with pytest.raises(WGSLValidationError, match=r"(?is)compute entry point:.*vertex"):
        validate_compute_block(device, wgsl, entry_point="vertex")
