"""Tests for the WGSL fused Q6_K x F32 MatVec kernel against the CPU reference."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wgsl_q6k_matvec as K  # noqa: E402


def _block(d, scales, q6):
    """Encode one Q6_K block from 256 unsigned 6-bit values (test helper)."""
    ql = np.zeros(128, dtype=np.uint8)
    qh = np.zeros(64, dtype=np.uint8)
    for half in range(2):
        for l in range(32):
            v = [int(q6[128 * half + l + k * 32]) & 63 for k in range(4)]
            ql[64 * half + l] = (v[0] & 0xF) | ((v[2] & 0xF) << 4)
            ql[64 * half + l + 32] = (v[1] & 0xF) | ((v[3] & 0xF) << 4)
            qh[32 * half + l] = (
                ((v[0] >> 4) & 3)
                | (((v[1] >> 4) & 3) << 2)
                | (((v[2] >> 4) & 3) << 4)
                | (((v[3] >> 4) & 3) << 6)
            )
    return (
        ql.tobytes()
        + qh.tobytes()
        + np.asarray(scales, dtype=np.int8).tobytes()
        + np.float16(d).tobytes()
    )


class ReferenceTests(unittest.TestCase):
    def test_q_of_32_is_zero_weight(self):
        raw = _block(1.0, np.full(16, 5), np.full(256, 32))
        self.assertTrue(np.all(K.dequant_q6k_blocks(raw, 1) == 0))

    def test_known_value_first_and_last_weights(self):
        q = np.full(256, 32)
        q[0] = 0    # weight = d*sc0*(0-32)
        q[255] = 63  # weight = d*sc15*(63-32)
        sc = np.full(16, 2)
        sc[15] = 3
        out = K.dequant_q6k_blocks(_block(0.5, sc, q), 1)
        self.assertEqual(out[0], np.float32(0.5 * 2 * -32))
        self.assertEqual(out[255], np.float32(0.5 * 3 * 31))

    def test_signed_scale_applied(self):
        q = np.full(256, 40)
        sc = np.full(16, -4)
        out = K.dequant_q6k_blocks(_block(1.0, sc, q), 1)
        self.assertTrue(np.all(out == np.float32(-4 * 8)))

    def test_matvec_reference_matches_dense_product(self):
        rng = np.random.default_rng(5)
        raw = K._random_q6k(4, rng)
        x = rng.standard_normal(512).astype(np.float32)
        w = K.dequant_q6k_blocks(raw, 4).reshape(2, 512)
        ref = K.matvec_reference(raw, 2, 2, x)
        self.assertTrue(np.allclose(ref, w @ x, rtol=1e-5, atol=1e-5))

    def test_short_buffer_rejected(self):
        with self.assertRaises(ValueError):
            K.dequant_q6k_blocks(b"\x00" * 209, 1)


class GpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = K.Q6KMatVec()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def test_random_multirow_multiblock_matches_reference(self):
        rng = np.random.default_rng(21)
        rows, bpr = 7, 3
        raw = K._random_q6k(rows * bpr, rng)
        x = rng.standard_normal(bpr * 256).astype(np.float32)
        gpu = self.kernel.matvec(raw, rows, bpr, x)
        ref = K.matvec_reference(raw, rows, bpr, x)
        self.assertEqual(gpu.shape, (rows,))
        self.assertTrue(np.allclose(gpu, ref, rtol=1e-3, atol=1e-3), (gpu, ref))

    def test_unit_vector_recovers_one_column(self):
        rng = np.random.default_rng(8)
        raw = K._random_q6k(2, rng)
        col = 300  # inside block 1
        x = np.zeros(512, dtype=np.float32)
        x[col] = 1.0
        gpu = self.kernel.matvec(raw, 1, 2, x)
        w = K.dequant_q6k_blocks(raw, 2).reshape(1, 512)
        self.assertTrue(np.allclose(gpu, w[:, col], rtol=1e-3, atol=1e-4))

    def test_zero_input_gives_zero_output(self):
        rng = np.random.default_rng(2)
        raw = K._random_q6k(3, rng)
        gpu = self.kernel.matvec(raw, 3, 1, np.zeros(256, dtype=np.float32))
        self.assertTrue(np.all(gpu == 0.0))

    def test_more_threads_than_blocks_still_correct(self):
        rng = np.random.default_rng(31)
        raw = K._random_q6k(1, rng)
        x = rng.standard_normal(256).astype(np.float32)
        gpu = self.kernel.matvec(raw, 1, 1, x)
        ref = K.matvec_reference(raw, 1, 1, x)
        self.assertTrue(np.allclose(gpu, ref, rtol=1e-3, atol=1e-3))

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            self.kernel.matvec(b"", 0, 1, np.zeros(256, dtype=np.float32))
        with self.assertRaises(ValueError):
            self.kernel.matvec(b"\x00" * 210, 1, 1, np.zeros(255, dtype=np.float32))
        with self.assertRaises(ValueError):
            self.kernel.matvec(b"\x00" * 10, 1, 1, np.zeros(256, dtype=np.float32))


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("WGSL_Q6K_MATVEC_TESTS: PASS")
    sys.exit(0 if ok else 1)
