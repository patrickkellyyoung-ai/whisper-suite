"""SILICON-168 live IQ4_XS fused WGSL GEMV tests on available adapters."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.ref_dequant import dequantize_iq4_xs  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402
from atlas.silicon.wgpu.kernels.iq4_xs_wgsl import (  # noqa: E402
    BLOCK_BYTES, IQ4_XS_GEMV_WGSL, iq4_xs_gemv,
)


def fixture(rows: int = 3, k: int = 512):
    rng = np.random.default_rng(168_2026)
    blocks = k // 256
    packed = np.zeros((rows, blocks, BLOCK_BYTES), dtype=np.uint8)
    for row in range(rows):
        for block in range(blocks):
            data = packed[row, block]
            struct.pack_into("<e", data, 0, 0.001 + row * 0.0002 + block * 0.0001)
            struct.pack_into("<H", data, 2, int(rng.integers(0, 65536)))
            data[4:8] = rng.integers(0, 256, size=4, dtype=np.uint8)
            data[8:136] = rng.integers(0, 256, size=128, dtype=np.uint8)
    x = rng.normal(0, 0.02, size=k).astype(np.float32)
    return packed.tobytes(), x, rows, k


def reference(raw: bytes, x: np.ndarray, rows: int, k: int) -> np.ndarray:
    matrix = np.asarray(dequantize_iq4_xs(raw), dtype=np.float32).reshape(rows, k)
    return matrix @ x


def distinct_adapters():
    selected = {}
    for info in WgpuComputeDriver.list_adapters():
        selected.setdefault((info.device, info.backend_type, info.adapter_type), info)
    return list(selected.values())


def test_iq4_xs_gemv_matches_ggml_reference_on_all_backends():
    raw, x, rows, k = fixture()
    expected = reference(raw, x, rows, k)
    adapters = distinct_adapters()
    assert adapters, "no WebGPU-compatible adapter is available"
    observed = set()
    for info in adapters:
        driver = get_wgpu_driver(adapter_index=info.index)
        actual = iq4_xs_gemv(raw, x, rows, k, driver=driver)
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-4,
                                   err_msg=f"{info.device} / {info.backend_type}")
        assert actual.shape == (rows,) and np.isfinite(actual).all()
        observed.add((info.device, info.backend_type, info.adapter_type))
        print(f"[IQ4_XS WGSL PASS] {info.device} / {info.backend_type} "
              f"({info.adapter_type}) max_diff={np.max(np.abs(actual-expected)):.2e}")
    assert observed == {(a.device, a.backend_type, a.adapter_type) for a in adapters}
    assert any(kind == "CPU" for _device, _backend, kind in observed)
    assert any(backend == "Vulkan" for _device, backend, _kind in observed)
    assert any(backend == "D3D12" for _device, backend, _kind in observed)


def test_kernel_handles_extreme_iq4_xs_scales_and_nibbles():
    raw = bytearray(BLOCK_BYTES)
    struct.pack_into("<e", raw, 0, 0.125)
    struct.pack_into("<H", raw, 2, 0xFFFF)
    raw[4:8] = bytes((0x00, 0xFF, 0x55, 0xAA))
    raw[8:] = bytes((n * 17) & 0xFF for n in range(128))
    x = np.ones(256, dtype=np.float32)
    expected = reference(bytes(raw), x, 1, 256)
    actual = iq4_xs_gemv(raw, x, 1, 256, adapter_index=0)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize("raw,x,rows,k,error", [
    (bytes(136), np.ones(256, dtype=np.float32), 0, 256, ValueError),
    (bytes(136), np.ones(255, dtype=np.float32), 1, 256, ValueError),
    (bytes(135), np.ones(256, dtype=np.float32), 1, 256, ValueError),
    (bytes(136), np.ones(256, dtype=np.float32), 1, 255, ValueError),
    (bytes(136), np.full(256, np.nan, dtype=np.float32), 1, 256, ValueError),
])
def test_invalid_shapes_and_non_finite_inputs_fail_before_gpu_dispatch(raw, x, rows, k, error):
    with pytest.raises(error):
        iq4_xs_gemv(raw, x, rows, k)


def test_shader_has_direct_packed_lookup_no_expanded_weight_matrix():
    assert "packed_weights: array<u32>" in IQ4_XS_GEMV_WGSL
    assert "IQ4_NL[code]" in IQ4_XS_GEMV_WGSL
    assert "input_vector[index] * scale" in IQ4_XS_GEMV_WGSL
    assert IQ4_XS_GEMV_WGSL.count("var<storage, read_write>") == 1
    assert "dequantized_weights" not in IQ4_XS_GEMV_WGSL


def main() -> int:
    import pytest

    result = int(pytest.main([str(Path(__file__).resolve()), "-q", "-s"]))
    if result == 0:
        print("SILICON-168 PASS: IQ4_XS fused WGSL GEMV")
        print("SILICON168_IQ4_XS_WGSL_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
