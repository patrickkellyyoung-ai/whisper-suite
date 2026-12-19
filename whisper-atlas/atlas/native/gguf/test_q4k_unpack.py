"""Numerical tests for the GGUF Q4_K unpacker and scale/min extractor."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import q4k_unpack as Q  # noqa: E402


def reference_dequant(d, dmin, scales, mins, nibbles):
    out = np.zeros(256, dtype=np.float32)
    for pos in range(256):
        g, within = divmod(pos, 64)
        sub = 2 * g + within // 32
        out[pos] = d * scales[sub] * nibbles[pos] - dmin * mins[sub]
    return out


class ScaleMinTests(unittest.TestCase):
    def test_round_trip_all_six_bit_values(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            sc = rng.integers(0, 64, size=8)
            mn = rng.integers(0, 64, size=8)
            raw = Q._pack_block(1.0, 1.0, sc, mn, np.zeros(256, dtype=int))
            got_sc, got_mn = Q.extract_scale_min(raw)
            self.assertTrue(np.array_equal(got_sc, sc))
            self.assertTrue(np.array_equal(got_mn, mn))

    def test_max_values_63(self):
        sc = np.full(8, 63)
        mn = np.full(8, 63)
        raw = Q._pack_block(1.0, 1.0, sc, mn, np.zeros(256, dtype=int))
        got_sc, got_mn = Q.extract_scale_min(raw)
        self.assertTrue(np.all(got_sc == 63) and np.all(got_mn == 63))

    def test_subblock_index_bounds(self):
        with self.assertRaises(ValueError):
            Q.get_scale_min(8, np.zeros(12, dtype=np.uint8))


class DequantTests(unittest.TestCase):
    def test_matches_reference_on_random_block(self):
        rng = np.random.default_rng(7)
        sc = rng.integers(0, 64, size=8)
        mn = rng.integers(0, 64, size=8)
        nib = rng.integers(0, 16, size=256)
        raw = Q._pack_block(0.25, 0.125, sc, mn, nib)
        out = Q.unpack_q4k(raw, 1)
        ref = reference_dequant(0.25, 0.125, sc, mn, nib)
        self.assertTrue(np.allclose(out, ref, rtol=1e-6, atol=1e-6))

    def test_zero_scale_and_min_yields_zero(self):
        raw = Q._pack_block(2.0, 3.0, np.zeros(8), np.zeros(8), np.full(256, 9))
        out = Q.unpack_q4k(raw, 1)
        self.assertTrue(np.all(out == 0))

    def test_all_nibbles_zero_gives_negative_min(self):
        raw = Q._pack_block(1.0, 1.0, np.zeros(8), np.full(8, 2), np.zeros(256))
        out = Q.unpack_q4k(raw, 1)
        self.assertTrue(np.all(out == -2.0))

    def test_multiple_blocks_are_independent(self):
        b1 = Q._pack_block(1.0, 0.0, np.full(8, 1), np.zeros(8), np.full(256, 1))
        b2 = Q._pack_block(2.0, 0.0, np.full(8, 3), np.zeros(8), np.full(256, 2))
        out = Q.unpack_q4k(b1 + b2, 2)
        self.assertTrue(np.all(out[:256] == 1.0))
        self.assertTrue(np.all(out[256:] == 12.0))

    def test_fp16_scales_are_honoured(self):
        raw = Q._pack_block(0.5, 0.0, np.full(8, 2), np.zeros(8), np.full(256, 4))
        out = Q.unpack_q4k(raw, 1)
        self.assertTrue(np.all(out == np.float32(0.5 * 2 * 4)))


class ValidationTests(unittest.TestCase):
    def test_short_buffer_rejected(self):
        with self.assertRaises(ValueError):
            Q.unpack_q4k(b"\x00" * 143, 1)

    def test_negative_block_count_rejected(self):
        with self.assertRaises(ValueError):
            Q.unpack_q4k(b"", -1)

    def test_zero_blocks_returns_empty(self):
        out = Q.unpack_q4k(b"", 0)
        self.assertEqual(out.shape, (0,))

    def test_block_size_constants(self):
        self.assertEqual(Q.BLOCK_BYTES, 144)
        self.assertEqual(Q.BLOCK_WEIGHTS, 256)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("Q4K_UNPACK_TESTS: PASS")
    sys.exit(0 if ok else 1)
