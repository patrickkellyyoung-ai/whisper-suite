"""SILICON-162: packed nibble layouts, affine offsets and native GPU GEMV."""
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.kernels.q4_0_q4_1_wgsl import dequantize_q4, q4_0_gemv, q4_1_gemv


def packed_case(quant_type, rows=5, k=96):
    raw = bytearray()
    weights = []
    for block in range(rows * k // 32):
        scale = np.float16([0.125, -2, 3.5, 2**-20][block % 4])
        offset = np.float16([0.5, -1, 3, -2][block % 4])
        codes = ((np.arange(32) * 7 + block) % 16).astype(np.uint8)
        raw.extend(struct.pack("<e", scale))
        if quant_type == "q4_1":
            raw.extend(struct.pack("<e", offset))
        raw.extend((codes[:16] | (codes[16:] << 4)).tobytes())
        weights.extend(np.float32(scale) * (codes.astype(np.float32) - (8 if quant_type == "q4_0" else 0))
                       + (np.float32(offset) if quant_type == "q4_1" else 0))
    return bytes(raw), np.array(weights, dtype=np.float32).reshape(rows, k)


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
@pytest.mark.parametrize("quant_type", ["q4_0", "q4_1"])
def test_packed_nibbles_dequant_and_fused_gemv(vendor, backend, quant_type):
    driver = open_adapter(backend, vendor=vendor)
    raw, expected = packed_case(quant_type)
    actual = dequantize_q4(raw, 5, 96, quant_type=quant_type, driver=driver)
    np.testing.assert_array_equal(actual, expected)
    vector = np.linspace(-1, 1, 96, dtype=np.float32)
    kernel = q4_0_gemv if quant_type == "q4_0" else q4_1_gemv
    np.testing.assert_allclose(kernel(raw, vector, 5, 96, driver=driver),
                               expected.astype(np.float64) @ vector, rtol=2e-5, atol=3e-5)
    print("live packed Q4:", quant_type, driver.info)


@pytest.mark.parametrize("quant_type", ["q4_0", "q4_1"])
def test_small_unaligned_blocks_and_invalid_inputs(quant_type):
    raw, expected = packed_case(quant_type, 1, 32)
    np.testing.assert_array_equal(dequantize_q4(raw, 1, 32, quant_type=quant_type), expected)
    for data in (raw[:-1], raw + b"x"):
        with pytest.raises(ValueError, match="exactly"):
            dequantize_q4(data, 1, 32, quant_type=quant_type)
    with pytest.raises(ValueError, match="finite FP16"):
        dequantize_q4(struct.pack("<e", float("inf")) + raw[2:], 1, 32, quant_type=quant_type)
    with pytest.raises(ValueError, match="quant_type"):
        dequantize_q4(raw, 1, 32, quant_type="invalid")
    with pytest.raises(ValueError, match="vector"):
        q4_0_gemv(packed_case("q4_0", 1, 32)[0], np.ones(31), 1, 32)
    for kernel in (q4_0_gemv, q4_1_gemv):
        with pytest.raises(ValueError, match="vector"):
            kernel(raw, None, 1, 32)
