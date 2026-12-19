"""GPU tests for atlas/native/runtime/wgsl_gqa_decode.py (ATLAS3-047-R2).

Compares the flash-style GQA/MQA decode shader with an explicit-softmax float64
reference. Covers MQA (1 KV head), GQA (grouped), MHA (KV = H), single-token
context, large scores (where the online max matters), a cache whose capacity is
larger than ctx_len, and validation of head grouping and lengths.

Run:  python -I atlas\\native\\runtime\\test_wgsl_gqa_decode.py   (prints ATLAS3-047-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wgsl_gqa_decode as ga  # noqa: E402


def make(n_heads, n_kv, dim, cap, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    q = (rng.standard_normal((n_heads, dim)) * scale).astype(np.float32)
    k = (rng.standard_normal((n_kv, cap, dim)) * scale).astype(np.float32)
    v = rng.standard_normal((n_kv, cap, dim)).astype(np.float32)
    return q, k, v


class GpuGqaDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = ga.GqaDecodeKernel()
        except ga.GqaDecodeError as exc:
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _check(self, n_heads, n_kv, dim, cap, ctx_len, seed, scale=1.0):
        q, k, v = make(n_heads, n_kv, dim, cap, seed, scale)
        got = self.kernel(q, k, v, ctx_len).astype(np.float64)
        want = ga.reference(q, k, v, ctx_len)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)

    def test_grouped_query_attention(self):
        self._check(n_heads=8, n_kv=2, dim=32, cap=64, ctx_len=40, seed=1)

    def test_multi_query_attention_single_kv_head(self):
        self._check(n_heads=16, n_kv=1, dim=64, cap=50, ctx_len=50, seed=2)

    def test_multi_head_attention_kv_equals_heads(self):
        self._check(n_heads=4, n_kv=4, dim=16, cap=20, ctx_len=7, seed=3)

    def test_more_heads_than_one_workgroup(self):
        self._check(n_heads=96, n_kv=8, dim=8, cap=12, ctx_len=12, seed=4)

    def test_single_token_context_returns_that_value(self):
        q, k, v = make(4, 2, 8, 4, seed=5)
        got = self.kernel(q, k, v, 1).astype(np.float64)
        for h in range(4):
            np.testing.assert_allclose(got[h], v[h // 2, 0].astype(np.float64), rtol=1e-5, atol=1e-6)

    def test_large_scores_stay_stable(self):
        self._check(n_heads=2, n_kv=1, dim=16, cap=30, ctx_len=30, seed=6, scale=20.0)

    def test_cache_beyond_ctx_len_is_ignored(self):
        q, k, v = make(2, 1, 8, 32, seed=7)
        k2, v2 = k.copy(), v.copy()
        k2[:, 10:] = 1e3   # garbage past ctx_len must not matter
        v2[:, 10:] = -1e3
        a = self.kernel(q, k, v, 10)
        b = self.kernel(q, k2, v2, 10)
        np.testing.assert_array_equal(a, b)

    def test_head_dim_128_is_supported(self):
        self._check(n_heads=2, n_kv=2, dim=128, cap=16, ctx_len=9, seed=8)

    def test_repeat_calls_are_deterministic(self):
        q, k, v = make(8, 2, 32, 24, seed=9)
        np.testing.assert_array_equal(self.kernel(q, k, v, 24), self.kernel(q, k, v, 24))


class GqaValidationTests(unittest.TestCase):
    def setUp(self):
        self.q, self.k, self.v = make(4, 2, 8, 6, seed=0)

    def test_heads_must_group_evenly(self):
        q = np.zeros((3, 8), dtype=np.float32)
        with self.assertRaises(ga.GqaDecodeError):
            ga.validate(q, self.k, self.v, 4)

    def test_ctx_len_within_capacity(self):
        for bad in (0, 7, -1, True, 2.0):
            with self.assertRaises(ga.GqaDecodeError, msg=repr(bad)):
                ga.validate(self.q, self.k, self.v, bad)

    def test_head_dim_limit(self):
        q = np.zeros((2, 129), dtype=np.float32)
        k = np.zeros((1, 4, 129), dtype=np.float32)
        with self.assertRaises(ga.GqaDecodeError):
            ga.validate(q, k, k.copy(), 2)

    def test_cache_shapes_must_agree(self):
        with self.assertRaises(ga.GqaDecodeError):
            ga.validate(self.q, self.k, self.v[:, :5], 2)
        with self.assertRaises(ga.GqaDecodeError):
            ga.validate(self.q, self.k[:, :, :4], self.v[:, :, :4], 2)

    def test_dtype_and_finiteness(self):
        with self.assertRaises(ga.GqaDecodeError):
            ga.validate(self.q.astype(np.float64), self.k, self.v, 2)
        bad = self.k.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ga.GqaDecodeError):
            ga.validate(self.q, bad, self.v, 2)

    def test_reference_single_token_is_value_row(self):
        out = ga.reference(self.q, self.k, self.v, 1)
        np.testing.assert_allclose(out[0], self.v[0, 0], rtol=1e-9)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-047-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
