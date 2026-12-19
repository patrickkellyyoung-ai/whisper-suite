"""SILICON-161: byte-level packed Q8_0 across word boundaries and real GEMV."""
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.kernels.q8_0_wgsl import dequantize_q8_0, q8_0_gemv


def packed_case(rows, k):
    scales = [0.125, -2.0, 3.5, 2**-20, 0.75]
    raw = bytearray()
    weights = []
    for block in range(rows * k // 32):
        quant = ((np.arange(32) + block * 32) % 256 - 128).astype(np.int8)
        scale = np.float16(scales[block % len(scales)])
        raw.extend(struct.pack("<e", scale))
        raw.extend(quant.tobytes())
        weights.extend(np.float32(scale) * quant.astype(np.float32))
    return bytes(raw), np.array(weights, dtype=np.float32).reshape(rows, k)


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_packed_dequant_and_fused_gemv(vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    raw, expected = packed_case(5, 96)
    actual = dequantize_q8_0(raw, 5, 96, driver=driver)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    vector = np.linspace(-1, 1, 96, dtype=np.float32)
    np.testing.assert_allclose(q8_0_gemv(raw, vector, 5, 96, driver=driver),
                               expected.astype(np.float64) @ vector, rtol=2e-5, atol=3e-5)
    print("live packed Q8_0 dequant/GEMV:", driver.info)


def test_single_odd_block_padding_zero_scale_and_signed_codes():
    driver = open_adapter()
    raw, expected = packed_case(1, 32)
    assert len(raw) == 34
    np.testing.assert_array_equal(dequantize_q8_0(raw, 1, 32, driver=driver), expected)
    np.testing.assert_allclose(q8_0_gemv(raw, np.ones(32), 1, 32, driver=driver), expected.sum(axis=1))
    zero = struct.pack("<e", 0.0) + np.arange(-16, 16, dtype=np.int8).tobytes()
    np.testing.assert_array_equal(dequantize_q8_0(zero, 1, 32, driver=driver), np.zeros((1, 32)))


def test_invalid_shapes_lengths_scales_and_vectors():
    raw, _ = packed_case(1, 32)
    for data, rows, k in ((raw[:-1], 1, 32), (raw + b"x", 1, 32), (raw, 0, 32), (raw, 1, 31)):
        with pytest.raises(ValueError):
            dequantize_q8_0(data, rows, k)
    with pytest.raises(ValueError, match="finite FP16"):
        dequantize_q8_0(struct.pack("<e", float("nan")) + bytes(32), 1, 32)
    for vector in (np.ones(31), np.full(32, float("nan"))):
        with pytest.raises(ValueError, match="vector"):
            q8_0_gemv(raw, vector, 1, 32)
    with pytest.raises(TypeError, match="uint8"):
        dequantize_q8_0(np.arange(34, dtype=np.float32), 1, 32)
