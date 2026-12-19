"""Tests for automatic context clamping to available VRAM."""
import os
import shutil
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import auto_ctx_clamp as C  # noqa: E402

MIB = C.MIB


def _geom(**kw):
    base = dict(n_layers=28, n_kv_heads=4, head_dim=128, weight_bytes=600 * MIB, model_max_ctx=32768)
    base.update(kw)
    return C.ModelGeometry(**base)


class GeometryTests(unittest.TestCase):
    def test_kv_bytes_per_token_formula(self):
        g = _geom()
        self.assertEqual(g.kv_bytes_per_token, 2 * 28 * 4 * 128 * 2)

    def test_q8_cache_halves_per_element_cost(self):
        self.assertEqual(_geom(kv_bytes_per_element=1).kv_bytes_per_token, _geom().kv_bytes_per_token // 2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            _geom(n_layers=0)
        with self.assertRaises(ValueError):
            _geom(weight_bytes=-1)


class MaxContextTests(unittest.TestCase):
    def test_exact_budget_arithmetic(self):
        g = _geom()
        free = 2000 * MIB
        expected_budget = int(free * 0.9) - g.weight_bytes - 256 * MIB
        self.assertEqual(C.max_context_for_vram(free, g), expected_budget // g.kv_bytes_per_token)

    def test_no_room_gives_zero(self):
        self.assertEqual(C.max_context_for_vram(700 * MIB, _geom()), 0)

    def test_more_memory_gives_more_context(self):
        g = _geom()
        self.assertLess(C.max_context_for_vram(1024 * MIB, g), C.max_context_for_vram(4096 * MIB, g))

    def test_safety_reduces_budget(self):
        g = _geom()
        self.assertGreater(C.max_context_for_vram(4096 * MIB, g, safety=1.0),
                           C.max_context_for_vram(4096 * MIB, g, safety=0.5))

    def test_validation(self):
        with self.assertRaises(ValueError):
            C.max_context_for_vram(-1, _geom())
        with self.assertRaises(ValueError):
            C.max_context_for_vram(MIB, _geom(), safety=0.0)


class ClampTests(unittest.TestCase):
    def test_request_fits_unchanged(self):
        ctx, clamped = C.clamp_context(1024, 8192 * MIB, _geom())
        self.assertEqual(ctx, 1024)
        self.assertFalse(clamped)

    def test_request_above_fit_is_clamped(self):
        g = _geom()
        ctx, clamped = C.clamp_context(32768, 1024 * MIB, g)
        self.assertTrue(clamped)
        self.assertEqual(ctx, C.max_context_for_vram(1024 * MIB, g))

    def test_clamped_context_actually_fits(self):
        g = _geom()
        free = 1024 * MIB
        ctx, _ = C.clamp_context(32768, free, g)
        used = ctx * g.kv_bytes_per_token + g.weight_bytes + 256 * MIB
        self.assertLessEqual(used, int(free * 0.9))

    def test_model_max_caps_even_with_lots_of_memory(self):
        ctx, clamped = C.clamp_context(100000, 64 * 1024 * MIB, _geom(model_max_ctx=4096))
        self.assertEqual(ctx, 4096)
        self.assertTrue(clamped)

    def test_min_context_that_cannot_fit_refuses(self):
        with self.assertRaises(C.ContextFitError):
            C.clamp_context(4096, 700 * MIB, _geom(), min_ctx=512)

    def test_validation(self):
        with self.assertRaises(ValueError):
            C.clamp_context(0, MIB * 1024, _geom())
        with self.assertRaises(ValueError):
            C.clamp_context(10, MIB * 1024, _geom(), min_ctx=0)


class NvidiaSmiTests(unittest.TestCase):
    def test_reads_free_vram_from_real_gpu(self):
        if shutil.which("nvidia-smi") is None:
            self.skipTest("nvidia-smi not available on this host")
        free = C.free_vram_bytes_nvidia(0)
        self.assertGreater(free, 0)
        self.assertEqual(free % MIB, 0)

    def test_missing_gpu_index_raises(self):
        if shutil.which("nvidia-smi") is None:
            self.skipTest("nvidia-smi not available on this host")
        with self.assertRaises(Exception):
            C.free_vram_bytes_nvidia(99)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (GeometryTests, MaxContextTests, ClampTests, NvidiaSmiTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("AUTO_CTX_CLAMP_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
