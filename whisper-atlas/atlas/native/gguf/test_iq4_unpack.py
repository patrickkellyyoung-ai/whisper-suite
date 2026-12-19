"""Numerical tests for IQ4_NL and IQ4_XS lookup-table dequantizers."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import iq4_unpack as I  # noqa: E402

TABLE = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def pack_nl_block(d, nibbles):
    """Encode one 32-weight IQ4_NL block from 32 nibble indices."""
    nib = [int(x) & 0xF for x in nibbles]
    qs = bytes((nib[j] | (nib[j + 16] << 4)) for j in range(16))
    return np.array([d], dtype="<f2").tobytes() + qs


def pack_xs_block(d, ls, nibbles):
    """Encode one 256-weight IQ4_XS super-block. ls: eight 6-bit sub-block scales."""
    ls = [int(x) & 63 for x in ls]
    scales_l = bytearray(4)
    scales_h = 0
    for ib in range(8):
        scales_l[ib // 2] |= (ls[ib] & 0xF) << (4 * (ib % 2))
        scales_h |= ((ls[ib] >> 4) & 3) << (2 * ib)
    nib = [int(x) & 0xF for x in nibbles]
    qs = bytearray(128)
    for ib in range(8):
        for j in range(16):
            qs[16 * ib + j] = nib[32 * ib + j] | (nib[32 * ib + 16 + j] << 4)
    head = np.array([d], dtype="<f2").tobytes() + np.array([scales_h], dtype="<u2").tobytes()
    return head + bytes(scales_l) + bytes(qs)


class IQ4NLTests(unittest.TestCase):
    def test_table_matches_ggml(self):
        self.assertEqual(list(I.KVALUES_IQ4NL.astype(int)), TABLE)

    def test_random_blocks_match_reference(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            d = float(rng.uniform(0.01, 2.0))
            nib = rng.integers(0, 16, size=32)
            out = I.dequant_iq4_nl(pack_nl_block(d, nib), 1)
            ref = np.array([d * TABLE[n] for n in nib], dtype=np.float32)
            self.assertTrue(np.allclose(out, ref, rtol=1e-3, atol=1e-3))

    def test_low_nibble_is_first_half_high_is_second(self):
        nib = np.zeros(32, dtype=int)
        nib[0] = 15  # first half, low nibble of byte 0
        nib[16] = 0  # second half
        out = I.dequant_iq4_nl(pack_nl_block(1.0, nib), 1)
        self.assertEqual(out[0], 113.0)
        self.assertEqual(out[16], -127.0)

    def test_multi_block_length(self):
        raw = pack_nl_block(1.0, np.zeros(32, dtype=int)) * 3
        self.assertEqual(I.dequant_iq4_nl(raw, 3).shape, (96,))

    def test_zero_blocks(self):
        self.assertEqual(I.dequant_iq4_nl(b"", 0).shape, (0,))

    def test_short_buffer_rejected(self):
        with self.assertRaises(ValueError):
            I.dequant_iq4_nl(b"\x00" * 17, 1)


class IQ4XSTests(unittest.TestCase):
    def test_random_superblock_matches_reference(self):
        rng = np.random.default_rng(11)
        for _ in range(10):
            d = float(rng.uniform(0.01, 1.0))
            ls = rng.integers(0, 64, size=8)
            nib = rng.integers(0, 16, size=256)
            out = I.dequant_iq4_xs(pack_xs_block(d, ls, nib), 1)
            ref = np.array(
                [d * (int(ls[p // 32]) - 32) * TABLE[nib[p]] for p in range(256)],
                dtype=np.float32,
            )
            self.assertTrue(np.allclose(out, ref, rtol=1e-3, atol=1e-2))

    def test_scale_zero_gives_negative_offset_factor(self):
        # ls = 32 -> dl = 0, so every output is zero regardless of nibbles
        out = I.dequant_iq4_xs(pack_xs_block(1.0, np.full(8, 32), np.full(256, 9)), 1)
        self.assertTrue(np.all(out == 0))

    def test_high_bits_of_scale_are_used(self):
        # ls = 63 needs the two high bits from scales_h; ls = 16 needs none
        out_hi = I.dequant_iq4_xs(pack_xs_block(1.0, np.full(8, 63), np.full(256, 8)), 1)
        self.assertTrue(np.all(out_hi == np.float32((63 - 32) * 1.0)))
        out_lo = I.dequant_iq4_xs(pack_xs_block(1.0, np.full(8, 16), np.full(256, 8)), 1)
        self.assertTrue(np.all(out_lo == np.float32((16 - 32) * 1.0)))

    def test_multi_superblock_length(self):
        raw = pack_xs_block(1.0, np.full(8, 33), np.zeros(256, dtype=int)) * 2
        self.assertEqual(I.dequant_iq4_xs(raw, 2).shape, (512,))

    def test_short_buffer_rejected(self):
        with self.assertRaises(ValueError):
            I.dequant_iq4_xs(b"\x00" * 135, 1)

    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            I.dequant_iq4_xs(b"", -1)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("IQ4_UNPACK_TESTS: PASS")
    sys.exit(0 if ok else 1)
