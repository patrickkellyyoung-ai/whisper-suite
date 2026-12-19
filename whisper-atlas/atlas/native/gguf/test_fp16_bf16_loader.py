"""Numerical correctness and edge-case tests for fp16_bf16_loader."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fp16_bf16_loader as L  # noqa: E402


class F16Tests(unittest.TestCase):
    def test_exact_values_round_trip(self):
        src = np.array([0.0, -0.0, 1.0, -2.5, 65504.0], dtype="<f2")
        out = L.load_tensor(src.tobytes(), L.GGML_TYPE_F16, (5,))
        self.assertTrue(np.array_equal(out, src.astype(np.float32)))

    def test_subnormal_and_inf(self):
        src = np.array([2.0 ** -24, np.inf, -np.inf], dtype="<f2")
        out = L.f16_bytes_to_f32(src.tobytes(), 3)
        self.assertEqual(out[0], np.float32(2.0 ** -24))
        self.assertTrue(np.isposinf(out[1]))
        self.assertTrue(np.isneginf(out[2]))

    def test_nan_preserved(self):
        src = np.array([np.nan], dtype="<f2")
        out = L.f16_bytes_to_f32(src.tobytes(), 1)
        self.assertTrue(np.isnan(out[0]))

    def test_short_buffer_rejected(self):
        with self.assertRaises(ValueError):
            L.f16_bytes_to_f32(b"\x00\x00", 2)


class BF16Tests(unittest.TestCase):
    def test_encode_known_bit_patterns(self):
        bits = L.f32_to_bf16_bits(np.array([1.0, -2.0, 0.5], dtype=np.float32))
        self.assertEqual(list(bits), [0x3F80, 0xC000, 0x3F00])

    def test_round_to_nearest_even_tie_down(self):
        # 0x3F808000 is exactly halfway; lower 16 bits 0x8000 with even LSB -> stays 0x3F80
        val = np.array([np.uint32(0x3F808000).view(np.float32)])
        self.assertEqual(int(L.f32_to_bf16_bits(val)[0]), 0x3F80)

    def test_round_to_nearest_even_tie_up(self):
        # 0x3F818000 is halfway with odd LSB -> rounds up to 0x3F82
        val = np.array([np.uint32(0x3F818000).view(np.float32)])
        self.assertEqual(int(L.f32_to_bf16_bits(val)[0]), 0x3F82)

    def test_round_above_half_goes_up(self):
        val = np.array([np.uint32(0x3F808001).view(np.float32)])
        self.assertEqual(int(L.f32_to_bf16_bits(val)[0]), 0x3F81)

    def test_nan_stays_nan(self):
        val = np.array([np.nan], dtype=np.float32)
        bits = L.f32_to_bf16_bits(val)
        self.assertTrue(np.isnan(L.bf16_bits_to_f32(bits)[0]))

    def test_inf_stays_inf(self):
        val = np.array([np.inf, -np.inf], dtype=np.float32)
        out = L.bf16_bits_to_f32(L.f32_to_bf16_bits(val))
        self.assertTrue(np.isposinf(out[0]) and np.isneginf(out[1]))

    def test_load_tensor_bytes(self):
        bits = L.f32_to_bf16_bits(np.array([3.0, -0.25], dtype=np.float32))
        raw = bits.astype("<u2").tobytes()
        out = L.load_tensor(raw, L.GGML_TYPE_BF16, (2,))
        self.assertTrue(np.array_equal(out, np.array([3.0, -0.25], dtype=np.float32)))

    def test_error_bound_on_random_values(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(10000).astype(np.float32)
        y = L.bf16_bits_to_f32(L.f32_to_bf16_bits(x))
        rel = np.abs(y - x) / np.maximum(np.abs(x), 1e-30)
        # BF16 has 8 significand bits: half-ULP relative error bound is 2**-8
        self.assertLessEqual(float(rel.max()), 2.0 ** -8 + 1e-7)


class ShapeTests(unittest.TestCase):
    def test_gguf_dims_reversed_to_row_major(self):
        vals = np.arange(6, dtype=np.float32)
        raw = L.f32_to_bf16_bits(vals).astype("<u2").tobytes()
        out = L.load_tensor(raw, L.GGML_TYPE_BF16, (3, 2))
        self.assertEqual(out.shape, (2, 3))

    def test_unsupported_type_rejected(self):
        with self.assertRaises(ValueError):
            L.load_tensor(b"\x00" * 4, 0, (1,))

    def test_negative_dim_rejected(self):
        with self.assertRaises(ValueError):
            L.load_tensor(b"", L.GGML_TYPE_F16, (-1,))


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("FP16_BF16_TESTS: PASS")
    sys.exit(0 if ok else 1)
