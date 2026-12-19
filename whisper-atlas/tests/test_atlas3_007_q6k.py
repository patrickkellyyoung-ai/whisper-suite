"""Tests for ATLAS3-007-R2: GGUF Q6_K unpacker and 6-bit sign-extended decoder.

Three independent checks:
1. Round trip: pack_block (written from the layout) then unpack_block must return
   exactly q * scale * d for random 6-bit values across many seeds.
2. Oracle: a per-index decoder written from the spec formula, not from the
   half/group loop, must agree with unpack_block on every weight.
3. Hand-checked edge cases: all -32, all 31, sign-extension of scales, length errors.
"""

import random
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.native.gguf.q6k_unpack import (  # noqa: E402
    BLOCK_BYTES,
    ERR_SIZE,
    QK_K,
    Q6KError,
    pack_block,
    unpack_block,
    unpack_row,
)


def oracle_weight(block: bytes, i: int) -> float:
    """Decode weight i directly from the spec. Written per index, not per loop."""
    ql, qh = block[0:128], block[128:192]
    scales = [b - 256 if b >= 128 else b for b in block[192:208]]
    d = struct.unpack("<e", block[208:210])[0]
    half, r = divmod(i, 128)
    group, l = divmod(r, 32)          # group 0..3 selects which of the four 32-runs
    qh_byte = qh[half * 32 + l]
    shift = 2 * group
    if group in (0, 1):
        low = ql[half * 64 + l + 32 * group] & 0x0F
    else:
        low = ql[half * 64 + l + 32 * (group - 2)] >> 4
    q = (low | (((qh_byte >> shift) & 3) << 4)) - 32
    sc = scales[half * 8 + group * 2 + (l // 16)]
    return d * sc * q


def random_block(rng: random.Random):
    q = [rng.randint(-32, 31) for _ in range(QK_K)]
    scales = [rng.randint(-128, 127) for _ in range(16)]
    d = rng.uniform(-2.0, 2.0)
    d = struct.unpack("<e", struct.pack("<e", d))[0]  # store at fp16 precision
    return q, scales, d


@pytest.mark.parametrize("seed", range(40))
def test_round_trip_is_exact_for_random_blocks(seed):
    rng = random.Random(seed)
    q, scales, d = random_block(rng)
    block = pack_block(q, scales, d)
    assert len(block) == BLOCK_BYTES
    out = unpack_block(block)
    expected = [d * scales[i // 16] * q[i] for i in range(QK_K)]
    assert out == pytest.approx(expected, rel=0, abs=0)


@pytest.mark.parametrize("seed", range(40))
def test_decoder_agrees_with_per_index_oracle(seed):
    rng = random.Random(1000 + seed)
    q, scales, d = random_block(rng)
    block = pack_block(q, scales, d)
    out = unpack_block(block)
    for i in range(QK_K):
        assert out[i] == oracle_weight(block, i), f"weight {i}"


def test_all_minimum_values_decode_to_minus_32_times_scale():
    block = pack_block([-32] * QK_K, [1] * 16, 1.0)
    assert unpack_block(block) == [-32.0] * QK_K


def test_all_maximum_values_decode_to_31_times_scale():
    block = pack_block([31] * QK_K, [2] * 16, 0.5)
    assert unpack_block(block) == [31.0] * QK_K


def test_zero_bytes_decode_to_minus_32_not_zero():
    # ql = qh = 0 means each unsigned 6-bit value is 0, which is -32 after sign extension.
    block = bytes(128 + 64) + bytes([1] * 16) + struct.pack("<e", 1.0)
    out = unpack_block(block)
    assert out == [-32.0] * QK_K


def test_negative_scales_flip_the_sign():
    q = [5] * QK_K
    pos = unpack_block(pack_block(q, [3] * 16, 1.0))
    neg = unpack_block(pack_block(q, [-3] * 16, 1.0))
    assert all(a == -b for a, b in zip(pos, neg))
    assert pos[0] == 15.0


def test_each_16_weight_group_uses_its_own_scale():
    scales = list(range(1, 17))
    block = pack_block([1] * QK_K, scales, 1.0)
    out = unpack_block(block)
    for sub in range(16):
        assert out[sub * 16] == scales[sub] * 1.0
        assert out[sub * 16 + 15] == scales[sub] * 1.0


def test_zero_scale_block_decodes_to_zeros():
    out = unpack_block(pack_block([17] * QK_K, [0] * 16, 3.5))
    assert out == [0.0] * QK_K


def test_super_scale_is_stored_as_fp16():
    block = pack_block([1] * QK_K, [1] * 16, 0.1)
    d16 = struct.unpack("<e", struct.pack("<e", 0.1))[0]
    # The packer takes signed values, so q=1 is stored and decodes as d * scale * 1.
    assert unpack_block(block)[0] == d16 * 1 * 1
    assert unpack_block(block)[0] != 0.1  # fp16 rounding is visible, so d really is stored as fp16


def test_unpack_row_concatenates_blocks_in_order():
    rng = random.Random(7)
    blocks, expected = [], []
    for _ in range(3):
        q, scales, d = random_block(rng)
        blocks.append(pack_block(q, scales, d))
        expected.extend(d * scales[i // 16] * q[i] for i in range(QK_K))
    row = unpack_row(b"".join(blocks), 3 * QK_K)
    assert row == expected


def test_block_with_wrong_length_is_refused():
    with pytest.raises(Q6KError) as e:
        unpack_block(bytes(209))
    assert e.value.code == ERR_SIZE


def test_row_length_not_multiple_of_256_is_refused():
    with pytest.raises(Q6KError) as e:
        unpack_row(bytes(BLOCK_BYTES), 255)
    assert e.value.code == ERR_SIZE


def test_row_with_wrong_byte_count_is_refused():
    with pytest.raises(Q6KError) as e:
        unpack_row(bytes(BLOCK_BYTES + 1), QK_K)
    assert e.value.code == ERR_SIZE


def test_pack_refuses_out_of_range_values():
    from atlas.native.gguf.q6k_unpack import pack_block as pb
    with pytest.raises(Q6KError) as e:
        pb([32] + [0] * (QK_K - 1), [1] * 16, 1.0)
    assert e.value.code == "out_of_range"
