"""CUDA tests for atlas/native/runtime/paged_kv_gpu.py (ATLAS3-053-R2).

Covers page allocation and reuse, block tables across page boundaries, FP16
round-trip, Q8_0 round-trip against a quantisation error bound, OutOfBlocks
atomicity, interleaved sequences on shared pages, and configuration validation.

Run:  python -I atlas\\native\\runtime\\test_paged_kv_gpu.py   (prints ATLAS3-053-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paged_kv_gpu as pk  # noqa: E402

CUDA = torch.cuda.is_available()


def rnd(t, h, d, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn((t, h, d), generator=g)


@unittest.skipUnless(CUDA, "CUDA not available")
class Fp16CacheTests(unittest.TestCase):
    def test_round_trip_across_page_boundaries(self):
        cache = pk.PagedKVCache(num_blocks=8, block_size=4, kv_heads=2, head_dim=16, dtype="fp16")
        cache.create("a")
        k, v = rnd(10, 2, 16, 1), rnd(10, 2, 16, 2)
        cache.append("a", k, v)
        kk, vv = cache.gather("a")
        self.assertEqual(tuple(kk.shape), (10, 2, 16))
        torch.testing.assert_close(kk.cpu(), k.half().float(), rtol=0, atol=0)
        torch.testing.assert_close(vv.cpu(), v.half().float(), rtol=0, atol=0)
        self.assertEqual(len(cache.block_table("a")), 3)  # ceil(10 / 4)

    def test_incremental_appends_match_single_append(self):
        cache = pk.PagedKVCache(num_blocks=8, block_size=3, kv_heads=1, head_dim=8, dtype="fp16")
        cache.create("a")
        k, v = rnd(7, 1, 8, 3), rnd(7, 1, 8, 4)
        for i in range(7):
            cache.append("a", k[i:i + 1], v[i:i + 1])
        kk, _ = cache.gather("a")
        torch.testing.assert_close(kk.cpu(), k.half().float(), rtol=0, atol=0)
        self.assertEqual(cache.length("a"), 7)

    def test_empty_sequence_gathers_zero_rows(self):
        cache = pk.PagedKVCache(num_blocks=2, block_size=4, kv_heads=1, head_dim=8, dtype="fp16")
        cache.create("e")
        kk, vv = cache.gather("e")
        self.assertEqual(tuple(kk.shape), (0, 1, 8))
        self.assertEqual(tuple(vv.shape), (0, 1, 8))

    def test_free_returns_pages_for_reuse(self):
        cache = pk.PagedKVCache(num_blocks=4, block_size=2, kv_heads=1, head_dim=8, dtype="fp16")
        cache.create("a")
        cache.append("a", rnd(8, 1, 8, 5), rnd(8, 1, 8, 6))
        self.assertEqual(cache.free_blocks, 0)
        returned = cache.free("a")
        self.assertEqual(returned, 4)
        self.assertEqual(cache.free_blocks, 4)
        cache.create("b")
        k = rnd(8, 1, 8, 7)
        cache.append("b", k, rnd(8, 1, 8, 8))
        kk, _ = cache.gather("b")
        torch.testing.assert_close(kk.cpu(), k.half().float(), rtol=0, atol=0)

    def test_interleaved_sequences_do_not_share_data(self):
        cache = pk.PagedKVCache(num_blocks=16, block_size=2, kv_heads=1, head_dim=8, dtype="fp16")
        cache.create("x")
        cache.create("y")
        kx, ky = rnd(5, 1, 8, 9), rnd(5, 1, 8, 10)
        for i in range(5):
            cache.append("x", kx[i:i + 1], kx[i:i + 1])
            cache.append("y", ky[i:i + 1], ky[i:i + 1])
        gx, _ = cache.gather("x")
        gy, _ = cache.gather("y")
        torch.testing.assert_close(gx.cpu(), kx.half().float(), rtol=0, atol=0)
        torch.testing.assert_close(gy.cpu(), ky.half().float(), rtol=0, atol=0)
        self.assertTrue(set(cache.block_table("x")).isdisjoint(cache.block_table("y")))


@unittest.skipUnless(CUDA, "CUDA not available")
class Q8CacheTests(unittest.TestCase):
    def test_q8_round_trip_within_bound(self):
        cache = pk.PagedKVCache(num_blocks=8, block_size=4, kv_heads=2, head_dim=64, dtype="q8_0")
        cache.create("a")
        k, v = rnd(9, 2, 64, 11), rnd(9, 2, 64, 12)
        cache.append("a", k, v)
        kk, vv = cache.gather("a")
        # Per group, error is at most half a quantisation step: amax / 127 / 2.
        bound_k = (k.reshape(9, 2, 2, 32).abs().amax(-1, keepdim=True) / 127.0 / 2 * 1.01)
        err = (kk.cpu() - k).reshape(9, 2, 2, 32).abs()
        self.assertTrue(bool((err <= bound_k + 1e-6).all()))
        err_v = (vv.cpu() - v).reshape(9, 2, 2, 32).abs()
        bound_v = (v.reshape(9, 2, 2, 32).abs().amax(-1, keepdim=True) / 127.0 / 2 * 1.01)
        self.assertTrue(bool((err_v <= bound_v + 1e-6).all()))

    def test_zero_group_stays_zero(self):
        cache = pk.PagedKVCache(num_blocks=2, block_size=2, kv_heads=1, head_dim=32, dtype="q8_0")
        cache.create("z")
        z = torch.zeros((2, 1, 32))
        cache.append("z", z, z)
        kk, vv = cache.gather("z")
        self.assertEqual(float(kk.abs().max()), 0.0)
        self.assertEqual(float(vv.abs().max()), 0.0)

    def test_q8_is_smaller_than_fp16(self):
        q8 = pk.PagedKVCache(num_blocks=1, block_size=1, kv_heads=8, head_dim=128, dtype="q8_0")
        f16 = pk.PagedKVCache(num_blocks=1, block_size=1, kv_heads=8, head_dim=128, dtype="fp16")
        self.assertLess(q8.bytes_per_token(), f16.bytes_per_token() * 0.6)
        self.assertAlmostEqual(q8.bytes_per_token(), 8 * 128 * 2 * (1 + 2 / 32))

    def test_q8_tensors_use_int8_codes(self):
        cache = pk.PagedKVCache(num_blocks=1, block_size=2, kv_heads=1, head_dim=32, dtype="q8_0")
        self.assertEqual(cache.k.dtype, torch.int8)
        self.assertEqual(cache.k_scale.dtype, torch.float16)


@unittest.skipUnless(CUDA, "CUDA not available")
class AllocatorSafetyTests(unittest.TestCase):
    def test_out_of_blocks_leaves_state_unchanged(self):
        cache = pk.PagedKVCache(num_blocks=2, block_size=2, kv_heads=1, head_dim=8, dtype="fp16")
        cache.create("a")
        cache.append("a", rnd(3, 1, 8, 1), rnd(3, 1, 8, 2))
        before_table = cache.block_table("a")
        before_free = cache.free_blocks
        with self.assertRaises(pk.OutOfBlocks):
            cache.append("a", rnd(4, 1, 8, 3), rnd(4, 1, 8, 4))
        self.assertEqual(cache.block_table("a"), before_table)
        self.assertEqual(cache.free_blocks, before_free)
        self.assertEqual(cache.length("a"), 3)

    def test_unknown_and_duplicate_sequences(self):
        cache = pk.PagedKVCache(num_blocks=2, block_size=2, kv_heads=1, head_dim=8, dtype="fp16")
        with self.assertRaises(pk.KVCacheError):
            cache.gather("nope")
        cache.create("a")
        with self.assertRaises(pk.KVCacheError):
            cache.create("a")

    def test_shape_mismatch_rejected(self):
        cache = pk.PagedKVCache(num_blocks=2, block_size=2, kv_heads=2, head_dim=8, dtype="fp16")
        cache.create("a")
        with self.assertRaises(pk.KVCacheError):
            cache.append("a", rnd(2, 1, 8, 1), rnd(2, 1, 8, 2))

    def test_zero_token_append_is_a_no_op(self):
        cache = pk.PagedKVCache(num_blocks=2, block_size=2, kv_heads=1, head_dim=8, dtype="fp16")
        cache.create("a")
        cache.append("a", torch.zeros((0, 1, 8)), torch.zeros((0, 1, 8)))
        self.assertEqual(cache.length("a"), 0)
        self.assertEqual(cache.free_blocks, 2)

    def test_free_unknown_sequence_raises(self):
        cache = pk.PagedKVCache(num_blocks=2, block_size=2, kv_heads=1, head_dim=8, dtype="fp16")
        with self.assertRaises(pk.KVCacheError):
            cache.free("ghost")


class ConfigValidationTests(unittest.TestCase):
    def test_unknown_dtype(self):
        with self.assertRaises(pk.KVCacheError):
            pk.PagedKVCache(1, 1, 1, 8, dtype="fp32", device="cpu")

    def test_q8_needs_multiple_of_32(self):
        with self.assertRaises(pk.KVCacheError):
            pk.PagedKVCache(1, 1, 1, 48, dtype="q8_0", device="cpu")

    def test_positive_integers_only(self):
        for kwargs in ({"num_blocks": 0}, {"block_size": -1}, {"kv_heads": True}, {"head_dim": 2.0}):
            args = {"num_blocks": 1, "block_size": 1, "kv_heads": 1, "head_dim": 8, "dtype": "fp16", "device": "cpu"}
            args.update(kwargs)
            with self.assertRaises(pk.KVCacheError, msg=repr(kwargs)):
                pk.PagedKVCache(**args)

    def test_quantise_dequantise_pure_cpu_math(self):
        x = torch.tensor([[0.0] * 31 + [127.0]])
        q, s = pk._quantize(x)
        self.assertEqual(int(q[0, 31]), 127)
        y = pk._dequantize(q.reshape(1, 1, 32), s.reshape(1, 1, 1))
        self.assertAlmostEqual(float(y[0, 0, 31]), 127.0, places=2)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-053-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
