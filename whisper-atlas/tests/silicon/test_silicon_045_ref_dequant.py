"""SILICON-045 acceptance tests: CPU reference decoders (Q4_K/Q6_K/IQ4_XS/IQ4_NL).

Known-answer vectors are computed by hand from the ggml block layouts;
the IQ4NL table assertion pins the codebook to ggml-common.h verbatim.
"""

import struct

import pytest

from atlas.silicon.ref_dequant import (
    BLOCK_BYTES,
    BLOCK_ELEMS,
    IQ4NL_TABLE,
    RefDequantError,
    dequantize,
    dequantize_by_type_id,
    dequantize_iq4_nl,
    dequantize_iq4_xs,
    dequantize_q4_k,
    dequantize_q6_k,
)


def test_iq4nl_table_matches_ggml_common():
    assert IQ4NL_TABLE == (
        -127, -104, -83, -65, -49, -35, -22, -10,
        1, 13, 25, 38, 53, 69, 89, 113,
    )


def test_block_size_table_matches_ggml():
    assert BLOCK_BYTES == {"Q4_K": 144, "Q6_K": 210, "IQ4_NL": 18, "IQ4_XS": 136}
    assert BLOCK_ELEMS == {"Q4_K": 256, "Q6_K": 256, "IQ4_NL": 32, "IQ4_XS": 256}


def test_q6k_zero_payload_and_known_nibbles():
    block = bytes(128) + bytes(64) + bytes([1] * 16) + struct.pack("<e", 1.0)
    out = dequantize_q6_k(block)
    assert len(out) == 256
    assert all(v == -32.0 for v in out)

    # One nonzero low nibble: ql[0] low nibble 0xF -> q1 = 15-32 = -17 at y[0].
    ql = bytearray(128)
    ql[0] = 0x0F
    block2 = bytes(ql) + bytes(64) + bytes([2] * 16) + struct.pack("<e", 0.5)
    out2 = dequantize_q6_k(block2)
    assert out2[0] == 0.5 * 2 * -17
    assert out2[64] == 0.5 * 2 * -32  # high nibble of ql[0] is 0


def test_q6k_high_bits_from_qh():
    ql = bytearray(128)
    qh = bytearray(64)
    qh[0] = 0b11100100  # fields: q1 bits0-1=00, q2 bits2-3=01, q3 bits4-5=10, q4 bits6-7=11
    block = bytes(ql) + bytes(qh) + bytes([1] * 16) + struct.pack("<e", 1.0)
    out = dequantize_q6_k(block)
    # y[0]: q=(0 | 0<<4)-32=-32; y[32]: ((qh>>2)&3)=1 -> 16-32=-16
    assert out[0] == -32.0
    assert out[32] == -16.0
    assert out[64] == -32 + 32  # q3: high field (qh>>4)&3 = 2 -> 32-32=0


def test_q4k_known_scales_and_nibbles():
    scales = bytearray(12)
    scales[0] = 2  # sub0 scale (j<4: scales[0]&63)
    scales[4] = 1  # sub0 min
    scales[1] = 3  # sub1 scale
    scales[5] = 0  # sub1 min
    qs = bytes([0x21] * 128)  # low nibble 1, high nibble 2
    block = struct.pack("<ee", 0.5, 0.25) + bytes(scales) + qs
    out = dequantize_q4_k(block)
    assert len(out) == 256
    assert out[0] == 0.5 * 2 * 1 - 0.25 * 1  # sub-block 0 low nibbles
    assert out[32] == 0.5 * 3 * 2 - 0.0  # sub-block 1 high nibbles


def test_q4k_upper_subblock_scale_packing():
    # j=4: d=(scales[8]&0xF)|((scales[0]>>6)<<4); m=(scales[8]>>4)|((scales[4]>>6)<<4)
    scales = bytearray(12)
    scales[8] = 0x21  # low nibble 1, high nibble 2
    scales[0] = 0xC0  # top bits 3 -> <<4 adds 48
    block = struct.pack("<ee", 1.0, 1.0) + bytes(scales) + bytes(128)
    out = dequantize_q4_k(block)
    # Sub-block 4 covers y[128:160]; q nibbles are 0 so y = -min*min4.
    # min4 = (scales[8]>>4) | ((scales[4]>>6)<<4) = 2 | 0 = 2 -> -2.0 inverse sign:
    # y = d*sc*0 - dmin*min = -1.0*2 = -2.0
    assert out[128] == -2.0
    assert out[160] == 0.0  # sub-block 5 min = (scales[9]>>4)|... = 0


def test_iq4nl_known_values():
    qs = bytes([0x10] * 16)  # low nibble 0 (-> -127), high nibble 1 (-> -104)
    block = struct.pack("<e", 2.0) + qs
    out = dequantize_iq4_nl(block)
    assert len(out) == 32
    assert out[0] == 2.0 * -127
    assert out[16] == 2.0 * -104
    assert all(v == 2.0 * -127 for v in out[:16])


def test_iq4xs_known_scale_and_table():
    # scales_h=0, scales_l=0 -> ls=0 -> dl = d*(0-32) = -32*d.
    block = struct.pack("<eH", 1.0, 0) + bytes(4) + bytes(128)
    out = dequantize_iq4_xs(block)
    assert len(out) == 256
    assert out[0] == -32 * -127
    # scales_l nibble trick: set scales_l[0]=0x20 -> ib=1: ls=(0x2&0xF)|0=2 -> dl=-30.
    block2 = struct.pack("<eH", 1.0, 0) + bytes([0x20, 0, 0, 0]) + bytes(128)
    out2 = dequantize_iq4_xs(block2)
    assert out2[32] == -30 * -127  # first element of sub-block ib=1
    assert out2[0] == -32 * -127  # ib=0 unaffected


def test_dispatch_and_type_ids():
    q6 = bytes(128) + bytes(64) + bytes([1] * 16) + struct.pack("<e", 1.0)
    assert dequantize("q6_k", q6) == dequantize_q6_k(q6)
    assert dequantize_by_type_id(14, q6) == dequantize_q6_k(q6)
    with pytest.raises(RefDequantError):
        dequantize("Q8_0", bytes(34))
    with pytest.raises(RefDequantError):
        dequantize_by_type_id(999, b"")


def test_length_validation():
    with pytest.raises(RefDequantError, match="multiple"):
        dequantize_q4_k(bytes(100))
    with pytest.raises(RefDequantError, match="multiple"):
        dequantize_iq4_xs(bytes(137))
    assert dequantize_q4_k(b"") == []
    assert dequantize_iq4_nl(b"") == []


def test_multi_block_lengths():
    block = struct.pack("<e", 1.0) + bytes(16)
    out = dequantize_iq4_nl(block * 3)
    assert len(out) == 96
    assert all(v == -127.0 for v in out)
