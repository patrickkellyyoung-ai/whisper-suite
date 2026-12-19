"""Tests for the WGSL flash-style causal prefill attention against a CPU reference."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wgsl_flash_prefill as F  # noqa: E402


def _qkv(t, heads, kv_heads, seed):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((t, heads, F.HEAD_DIM)).astype(np.float32)
    k = rng.standard_normal((t, kv_heads, F.HEAD_DIM)).astype(np.float32)
    v = rng.standard_normal((t, kv_heads, F.HEAD_DIM)).astype(np.float32)
    return q, k, v


class ReferenceTests(unittest.TestCase):
    def test_first_token_attends_only_to_itself(self):
        q, k, v = _qkv(4, 2, 2, 1)
        ref = F.attention_reference(q, k, v)
        self.assertTrue(np.allclose(ref[0], v[0], atol=1e-6))

    def test_causality_future_tokens_do_not_change_past_outputs(self):
        q, k, v = _qkv(6, 2, 2, 2)
        base = F.attention_reference(q, k, v)
        k2, v2 = k.copy(), v.copy()
        k2[5:] += 100.0
        v2[5:] -= 100.0
        changed = F.attention_reference(q, k2, v2)
        self.assertTrue(np.allclose(base[:5], changed[:5], atol=1e-5))

    def test_grouped_query_heads_share_kv(self):
        q, k, v = _qkv(3, 4, 2, 3)
        ref = F.attention_reference(q, k, v)
        # heads 0 and 1 use kv head 0; re-running with heads 1 as the only query must match
        q_single = q[:, 1:2, :].copy()
        ref_single = F.attention_reference(q_single, k[:, 0:1, :].copy(), v[:, 0:1, :].copy())
        self.assertTrue(np.allclose(ref[:, 1:2, :], ref_single, atol=1e-6))


class GpuFlashTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = F.FlashPrefill()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _check(self, t, heads, kv_heads, seed):
        q, k, v = _qkv(t, heads, kv_heads, seed)
        got = self.kernel.attend(q, k, v)
        ref = F.attention_reference(q, k, v)
        self.assertEqual(got.shape, (t, heads, F.HEAD_DIM))
        self.assertTrue(np.allclose(got, ref, rtol=1e-3, atol=1e-3), float(np.abs(got - ref).max()))

    def test_single_token(self):
        self._check(1, 2, 2, 10)

    def test_within_one_chunk(self):
        self._check(20, 2, 2, 11)

    def test_crosses_chunk_boundary(self):
        self._check(70, 4, 2, 12)

    def test_exact_multi_chunk(self):
        self._check(128, 2, 1, 13)

    def test_first_row_equals_value(self):
        q, k, v = _qkv(65, 1, 1, 14)
        got = self.kernel.attend(q, k, v)
        self.assertTrue(np.allclose(got[0, 0], v[0, 0], atol=1e-5))

    def test_head_dim_validation(self):
        with self.assertRaises(ValueError):
            self.kernel.attend(np.zeros((2, 1, 32), np.float32), np.zeros((2, 1, 32), np.float32),
                               np.zeros((2, 1, 32), np.float32))

    def test_gqa_divisibility_validation(self):
        q = np.zeros((2, 3, F.HEAD_DIM), np.float32)
        kv = np.zeros((2, 2, F.HEAD_DIM), np.float32)
        with self.assertRaises(ValueError):
            self.kernel.attend(q, kv, kv)

    def test_shape_mismatch_validation(self):
        q = np.zeros((2, 2, F.HEAD_DIM), np.float32)
        kv = np.zeros((3, 2, F.HEAD_DIM), np.float32)
        with self.assertRaises(ValueError):
            self.kernel.attend(q, kv, kv)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (ReferenceTests, GpuFlashTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("WGSL_FLASH_PREFILL_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
