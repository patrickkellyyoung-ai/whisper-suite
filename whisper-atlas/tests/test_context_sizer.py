"""Exact-byte and device-bottleneck regression tests for ATLAS-416."""
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.errors import OutOfMemoryError
from atlas.kv.context_sizer import (
    GIB, KVDeviceBudget, compute_safe_context, kv_bytes_per_token,
)
from atlas.memory.vram_planner import LLAMA3_8B, ModelShape, PlannerInputError


@pytest.mark.parametrize("gib", [6, 12])
@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16", "FP8", "Q8_0", "INT8"])
def test_six_and_twelve_gib_prevent_kv_oom(gib, dtype):
    devices = [KVDeviceBudget("cuda:0", gib * GIB, 20),
               KVDeviceBudget("cuda:1", 6 * GIB, 12)]
    result = compute_safe_context(LLAMA3_8B, devices, kv_dtype=dtype,
                                  batch_size=3, page_overhead_bytes=128)
    per_layer = kv_bytes_per_token(LLAMA3_8B, dtype, 3)
    for device in devices:
        page = device.num_layers * per_layer * 16 + 128
        required = ((result.max_context_len + 15) // 16) * page
        assert result.kv_bytes_by_device[device.name] == required
        assert required + device.reserve_bytes <= device.free_bytes
    assert any(result.kv_bytes_by_device[device.name] +
               device.num_layers * per_layer * 16 + 128 > device.usable_bytes
               for device in devices)


def test_skewed_device_placement_cannot_pool_vram():
    shape = ModelShape(4, 128, 256, 4, 2, 100)
    per_layer = kv_bytes_per_token(shape)
    devices = [KVDeviceBudget("cuda:0", per_layer * 3 * 32, 3, 0),
               KVDeviceBudget("cuda:1", GIB, 1, 0),
               KVDeviceBudget("unused", 0, 0, GIB)]
    result = compute_safe_context(shape, devices)
    assert result.max_context_len == 32
    assert result.limiting_devices == ("cuda:0",)
    assert result.kv_bytes_by_device["unused"] == 0


def test_batch_gqa_and_partial_pages_account_exactly():
    shape = ModelShape(2, 128, 256, 4, 1, 100)
    full = ModelShape(2, 128, 256, 4, 4, 100)
    assert kv_bytes_per_token(full) == 4 * kv_bytes_per_token(shape)
    device = KVDeviceBudget("cuda:0", 1024 * 1024, 2, 0)
    one = compute_safe_context(shape, [device], batch_size=1)
    two = compute_safe_context(shape, [device], batch_size=2)
    assert two.max_context_len == one.max_context_len // 2
    capped = compute_safe_context(shape, [device], max_context_len=17)
    assert capped.max_context_len == 17 and capped.allocated_tokens == 32
    assert capped.kv_bytes_by_device["cuda:0"] == 32 * 2 * kv_bytes_per_token(shape)


@pytest.mark.parametrize("dtype,format_string", [
    ("F32", "<33f"), ("F16", "<33e"), ("I8", "<33b"),
    ("FP8", "<33bf"), ("Q8_0", "<e32be32b"), ("INT8", "<f32bf32b"),
])
def test_storage_cost_matches_serialized_head_vectors(dtype, format_string):
    shape = ModelShape(1, 66, 128, 2, 1, 100)
    assert shape.head_dim == 33
    assert kv_bytes_per_token(shape, dtype, 2) == 4 * struct.calcsize(format_string)


def test_no_page_fits_raises_explicit_oom():
    shape = ModelShape(1, 128, 256, 4, 1, 100)
    page = kv_bytes_per_token(shape) * 16
    for free, reserve in ((page - 1, 0), (page, 1), (0, 100)):
        with pytest.raises(OutOfMemoryError) as error:
            compute_safe_context(shape, [KVDeviceBudget("cuda:0", free, 1, reserve)])
        assert "cuda:0" in error.value.cause
    assert compute_safe_context(shape, [KVDeviceBudget("cuda:0", page, 1, 0)]).max_context_len == 16


@pytest.mark.parametrize("kwargs", [
    {"kv_dtype": "Q4_0"}, {"batch_size": 0}, {"batch_size": True},
    {"page_tokens": 0}, {"page_overhead_bytes": -1}, {"max_context_len": 0},
])
def test_invalid_options_rejected(kwargs):
    with pytest.raises(PlannerInputError):
        compute_safe_context(LLAMA3_8B, [KVDeviceBudget("cuda:0", 6 * GIB, 32)], **kwargs)


def test_invalid_placement_rejected():
    for devices in ([], [KVDeviceBudget("cuda:0", GIB, 31)],
                    [KVDeviceBudget("cuda:0", GIB, 16),
                     KVDeviceBudget("cuda:0", GIB, 16)]):
        with pytest.raises(PlannerInputError):
            compute_safe_context(LLAMA3_8B, devices)
    for free in (-1, float("nan"), True):
        with pytest.raises(PlannerInputError):
            KVDeviceBudget("cuda:0", free, 32)


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("ATLAS_416_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
