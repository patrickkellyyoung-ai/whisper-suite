"""Numerical tests for the GGUF Q8_0 unpacker (ATLAS3-008)."""

import os
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import q8_0_unpack as q8  # noqa: E402


def oracle_decode(raw: bytes) -> list[float]:
    """Independent scalar decoder written with struct, not numpy."""
    out = []
    for off in range(0, len(raw), 34):
        (d_bits,) = struct.unpack_from("<H", raw, off)
        d = float(np.frombuffer(struct.pack("<H", d_bits), dtype="<f2")[0])
        for j in range(32):
            q = struct.unpack_from("<b", raw, off + 2 + j)[0]
            out.append(d * q)
    return out


def hand_block(scale: float, quants: list[int]) -> bytes:
    assert len(quants) == 32
    return np.float16(scale).tobytes() + struct.pack("<32b", *quants)


def test_block_size_constants():
    assert q8.BLOCK_BYTES == 34
    assert q8.QK8_0 == 32


def test_hand_built_block_decodes_exactly():
    quants = list(range(-16, 16))
    raw = hand_block(0.5, quants)
    out = q8.dequantize_q8_0(raw)
    np.testing.assert_allclose(out, np.array(quants, dtype=np.float32) * 0.5)


def test_scale_is_little_endian_fp16():
    raw = hand_block(2.0, [1] * 32)
    assert raw[:2] == struct.pack("<e", 2.0)
    assert q8.dequantize_q8_0(raw)[0] == pytest.approx(2.0)


def test_negative_quants_are_signed():
    raw = hand_block(1.0, [-128] + [127] * 31)
    out = q8.dequantize_q8_0(raw)
    assert out[0] == pytest.approx(-128.0)
    assert out[1] == pytest.approx(127.0)


def test_zero_scale_gives_zeros():
    out = q8.dequantize_q8_0(hand_block(0.0, [99] * 32))
    assert np.all(out == 0.0)


def test_multi_block_matches_scalar_oracle():
    rng = np.random.default_rng(7)
    raw = b"".join(
        hand_block(float(rng.uniform(0.001, 2.0)),
                   [int(x) for x in rng.integers(-128, 128, 32)])
        for _ in range(64)
    )
    vec = q8.dequantize_q8_0(raw)
    ref = np.array(oracle_decode(raw), dtype=np.float32)
    np.testing.assert_allclose(vec, ref, rtol=0, atol=0)


def test_unpack_exposes_structured_fields():
    raw = hand_block(0.25, list(range(32))) * 2
    blocks = q8.unpack_blocks(raw)
    assert blocks.shape == (2,)
    assert blocks["d"][0] == pytest.approx(0.25)
    assert list(blocks["qs"][1]) == list(range(32))


def test_partial_block_is_rejected():
    with pytest.raises(q8.Q8Error, match="multiple of 34"):
        q8.dequantize_q8_0(b"\x00" * 33)


def test_empty_buffer_gives_empty_output():
    assert q8.dequantize_q8_0(b"").size == 0


def test_accepts_bytearray_and_memoryview():
    raw = hand_block(1.5, [2] * 32)
    a = q8.dequantize_q8_0(bytearray(raw))
    b = q8.dequantize_q8_0(memoryview(raw))
    np.testing.assert_array_equal(a, b)


def test_accepts_uint8_numpy_array():
    raw = np.frombuffer(hand_block(1.5, [2] * 32), dtype=np.uint8)
    assert q8.dequantize_q8_0(raw)[0] == pytest.approx(3.0)


def test_rows_reshape_is_row_major():
    weights = np.arange(64, dtype=np.float32)
    raw = q8.quantize_q8_0(weights)
    mat = q8.dequantize_q8_0_rows(raw, rows=2, cols=32)
    assert mat.shape == (2, 32)
    np.testing.assert_allclose(mat.reshape(-1), weights, atol=weights.max() / 127 + 1e-6)


def test_rows_rejects_cols_not_multiple_of_32():
    raw = q8.quantize_q8_0(np.zeros(64, dtype=np.float32))
    with pytest.raises(q8.Q8Error, match="multiple of 32"):
        q8.dequantize_q8_0_rows(raw, rows=2, cols=24)


def test_rows_rejects_wrong_element_count():
    raw = q8.quantize_q8_0(np.zeros(64, dtype=np.float32))
    with pytest.raises(q8.Q8Error, match="expected"):
        q8.dequantize_q8_0_rows(raw, rows=3, cols=32)


@pytest.mark.parametrize("rows,cols", [(0, 32), (1, 0), (-1, 32)])
def test_rows_rejects_non_positive_shape(rows, cols):
    with pytest.raises(q8.Q8Error):
        q8.dequantize_q8_0_rows(b"", rows=rows, cols=cols)


def test_round_trip_error_within_half_step_per_block():
    rng = np.random.default_rng(42)
    w = rng.normal(0, 0.05, size=32 * 200).astype(np.float32)
    back = q8.dequantize_q8_0(q8.quantize_q8_0(w))
    blocks = w.reshape(-1, 32)
    scale = np.abs(blocks).max(axis=1) / 127.0
    err = np.abs(back.reshape(-1, 32) - blocks)
    # Quantisation error is at most half a step, plus fp16 rounding of the scale.
    assert np.all(err <= (scale[:, None] / 2) * 1.01 + 1e-6)


def test_round_trip_of_all_zero_block_is_zero():
    back = q8.dequantize_q8_0(q8.quantize_q8_0(np.zeros(32, dtype=np.float32)))
    assert np.all(back == 0.0)


def test_encoder_rejects_partial_block():
    with pytest.raises(q8.Q8Error):
        q8.quantize_q8_0(np.zeros(31, dtype=np.float32))


def test_output_dtype_is_float32():
    out = q8.dequantize_q8_0(hand_block(1.0, [1] * 32))
    assert out.dtype == np.float32


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-008-R2 PASS")
    raise SystemExit(code)
