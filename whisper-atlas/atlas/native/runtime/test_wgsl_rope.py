"""Tests for atlas/native/runtime/wgsl_rope.py (ATLAS3-043-R2).

Covers the numpy reference (standard adjacent-pair and NeoX split-half RoPE,
tables, partial rotary, mscale, validation, WGSL source structure) and runs the
actual WGSL compute shader on the WebGPU adapter when one is available.

Run:  python -I atlas\\native\\runtime\\test_wgsl_rope.py   (prints ATLAS3-043-R2_OK)
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wgsl_rope as rope  # noqa: E402


def unit_tables(tokens: int, half: int, c: float, s: float):
    return (np.full((tokens, half), c, dtype=np.float32),
            np.full((tokens, half), s, dtype=np.float32))


class ReferenceMathTests(unittest.TestCase):
    def test_neox_rotation_with_quarter_turn(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)  # 1 token, head_dim 4
        cos, sin = unit_tables(1, 2, 0.0, 1.0)
        out = rope.apply_rope(x, cos, sin, style="neox")
        np.testing.assert_allclose(out, [[-3.0, -4.0, 1.0, 2.0]], atol=1e-6)

    def test_standard_rotation_with_quarter_turn(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        cos, sin = unit_tables(1, 2, 0.0, 1.0)
        out = rope.apply_rope(x, cos, sin, style="standard")
        np.testing.assert_allclose(out, [[-2.0, 1.0, -4.0, 3.0]], atol=1e-6)

    def test_identity_tables_leave_x_unchanged(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((5, 3, 8)).astype(np.float32)
        cos, sin = unit_tables(5, 4, 1.0, 0.0)
        for style in ("standard", "neox"):
            np.testing.assert_allclose(rope.apply_rope(x, cos, sin, style=style), x, atol=1e-6)

    def test_mscale_multiplies_rotation(self):
        x = np.array([[1.0, 0.0]], dtype=np.float32)
        cos, sin = unit_tables(1, 1, 0.0, 1.0)
        out = rope.apply_rope(x, cos, sin, style="neox", mscale=2.5)
        np.testing.assert_allclose(out, [[0.0, 2.5]], atol=1e-6)

    def test_position_zero_is_identity_for_real_tables(self):
        cos, sin = rope.cos_sin_tables([0, 1, 2], 8)
        x = np.random.default_rng(2).standard_normal((3, 2, 8)).astype(np.float32)
        for style in ("standard", "neox"):
            out = rope.apply_rope(x, cos, sin, style=style)
            np.testing.assert_allclose(out[0], x[0], atol=1e-6)

    def test_rotation_preserves_pair_vector_norm(self):
        cos, sin = rope.cos_sin_tables([0, 3, 9], 8)
        x = np.random.default_rng(3).standard_normal((3, 2, 8)).astype(np.float32)
        for style in ("standard", "neox"):
            out = rope.apply_rope(x, cos, sin, style=style).astype(np.float64)
            for i in range(4):
                a, b = (2 * i, 2 * i + 1) if style == "standard" else (i, i + 4)
                before = x[:, :, a].astype(np.float64) ** 2 + x[:, :, b].astype(np.float64) ** 2
                after = out[:, :, a] ** 2 + out[:, :, b] ** 2
                np.testing.assert_allclose(after, before, rtol=1e-5, atol=1e-5)

    def test_two_rotations_compose_to_summed_position(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((4, 2, 8)).astype(np.float32)
        c3, s3 = rope.cos_sin_tables([3] * 4, 8)
        c4, s4 = rope.cos_sin_tables([4] * 4, 8)
        c7, s7 = rope.cos_sin_tables([7] * 4, 8)
        for style in ("standard", "neox"):
            mid = rope.apply_rope(x, c3, s3, style=style)
            twice = rope.apply_rope(mid, c4, s4, style=style)
            direct = rope.apply_rope(x, c7, s7, style=style)
            np.testing.assert_allclose(twice, direct, rtol=1e-5, atol=1e-5)

    def test_partial_rotary_copies_tail_unchanged(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=np.float32)
        cos, sin = unit_tables(1, 2, 0.0, 1.0)
        out = rope.apply_rope(x, cos, sin, style="neox", rotary_dim=4)
        np.testing.assert_allclose(out, [[-3.0, -4.0, 1.0, 2.0, 5.0, 6.0]], atol=1e-6)

    def test_two_dim_input_treated_as_single_head(self):
        x = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
        cos, sin = unit_tables(2, 2, 0.0, 1.0)
        out = rope.apply_rope(x, cos, sin, style="neox")
        self.assertEqual(out.shape, (2, 4))
        np.testing.assert_allclose(out, [[-3.0, -4.0, 1.0, 2.0]] * 2, atol=1e-6)

    def test_multi_head_and_token_tables_apply_independently(self):
        x = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
        cos = np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
        sin = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        out = rope.apply_rope(x, cos, sin, style="neox")
        np.testing.assert_allclose(out[0], x[0], atol=1e-6)   # token 0 identity
        # token 1 rotates every head identically
        for head in range(3):
            v = x[1, head]
            np.testing.assert_allclose(out[1, head], [-v[2], -v[3], v[0], v[1]], atol=1e-6)

    def test_reference_float64_matches_apply_rope(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((4, 2, 16)).astype(np.float32)
        cos, sin = rope.cos_sin_tables([0, 2, 5, 11], 16)
        ref = rope.reference(x, cos, sin, style="standard", mscale=1.1)
        got = rope.apply_rope(x, cos, sin, style="standard", mscale=1.1)
        np.testing.assert_allclose(got.astype(np.float64), ref, rtol=1e-5, atol=1e-5)


class TableTests(unittest.TestCase):
    def test_inv_freq_known_values(self):
        np.testing.assert_allclose(rope.inv_freq(4, 10000.0), [1.0, 0.01], atol=1e-7)
        self.assertEqual(rope.inv_freq(8).shape, (4,))

    def test_table_shapes_and_values(self):
        cos, sin = rope.cos_sin_tables([0, 1, 10], 8, theta_base=10000.0)
        self.assertEqual(cos.shape, (3, 4))
        self.assertEqual(sin.shape, (3, 4))
        self.assertEqual(cos.dtype, np.float32)
        np.testing.assert_allclose(cos[0], 1.0, atol=1e-6)
        np.testing.assert_allclose(sin[0], 0.0, atol=1e-6)
        freqs = rope.inv_freq(8, 10000.0).astype(np.float64)
        for p_idx, pos in enumerate([0, 1, 10]):
            for i in range(4):
                self.assertAlmostEqual(float(cos[p_idx, i]), math.cos(pos * freqs[i]), places=6)
                self.assertAlmostEqual(float(sin[p_idx, i]), math.sin(pos * freqs[i]), places=6)

    def test_invalid_inv_freq_arguments(self):
        for bad in (0, 3, -2, 2.0):
            with self.assertRaises(rope.RopeError):
                rope.inv_freq(bad)  # type: ignore[arg-type]
        with self.assertRaises(rope.RopeError):
            rope.inv_freq(8, theta_base=0)
        with self.assertRaises(rope.RopeError):
            rope.inv_freq(8, theta_base=float("nan"))

    def test_invalid_positions_rejected(self):
        with self.assertRaises(rope.RopeError):
            rope.cos_sin_tables([], 8)
        for bad in ([-1], [1.5], ["2"], [True]):
            with self.assertRaises(rope.RopeError):
                rope.cos_sin_tables(bad, 8)  # type: ignore[arg-type]


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1, 2, 4), dtype=np.float32)
        self.cos, self.sin = unit_tables(1, 2, 1.0, 0.0)

    def test_bad_style_rejected(self):
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(self.x, self.cos, self.sin, style="rotary")

    def test_wrong_dimensions_rejected(self):
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(np.zeros(4, dtype=np.float32), self.cos, self.sin)
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(np.zeros((1, 2, 4, 1), dtype=np.float32), self.cos, self.sin)

    def test_non_float32_x_and_tables_rejected(self):
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(self.x.astype(np.float64), self.cos, self.sin)
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(self.x, self.cos.astype(np.float64), self.sin)

    def test_non_finite_values_rejected(self):
        bad = self.x.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(bad, self.cos, self.sin)
        cos_bad = self.cos.copy()
        cos_bad[0, 0] = np.inf
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(self.x, cos_bad, self.sin)

    def test_odd_head_dim_rejected(self):
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(np.zeros((1, 3), dtype=np.float32), self.cos, self.sin)

    def test_rotary_dim_bounds_and_parity(self):
        for bad in (0, 1, 3, 6, -2):
            with self.assertRaises(rope.RopeError):
                rope.apply_rope(self.x, self.cos, self.sin, rotary_dim=bad)

    def test_table_shape_mismatch_rejected(self):
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(self.x, self.cos[:0], self.sin[:0])
        with self.assertRaises(rope.RopeError):
            rope.apply_rope(self.x, unit_tables(1, 1, 1.0, 0.0)[0],
                            unit_tables(1, 1, 1.0, 0.0)[1])

    def test_bad_mscale_rejected(self):
        for bad in (0.0, -1.0, float("nan"), "1"):
            with self.assertRaises(rope.RopeError):
                rope.apply_rope(self.x, self.cos, self.sin, mscale=bad)  # type: ignore[arg-type]


class ShaderSourceTests(unittest.TestCase):
    def test_shader_has_both_rotation_conventions(self):
        src = rope.WGSL_ROPE
        self.assertIn("@compute @workgroup_size(64)", src)
        self.assertIn("2u * i", src)            # standard adjacent pairs
        self.assertIn("i + half", src)          # NeoX split-half
        self.assertIn("rotary_dim / 2u", src)
        self.assertIn("i >= rotary_dim", src)   # tail copy
        self.assertIn("params[4]", src)

    def test_specialised_shaders_fix_style(self):
        self.assertIn("let style = 0u;", rope.WGSL_ROPE_STANDARD)
        self.assertIn("let style = 1u;", rope.WGSL_ROPE_NEOX)
        with self.assertRaises(rope.RopeError):
            rope.build_shader("interleaved")


class GpuRopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = rope.RopeKernel()
        except rope.RopeError as exc:
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _check(self, shape, positions, rdim=None, style="neox", mscale=1.0, seed=6):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(shape).astype(np.float32)
        head_dim = shape[-1]
        table_dim = head_dim if rdim is None else rdim
        cos, sin = rope.cos_sin_tables(positions, table_dim)
        got = self.kernel(x, cos, sin, style=style, rotary_dim=rdim, mscale=mscale)
        want = rope.reference(x, cos, sin, style=style, rotary_dim=rdim, mscale=mscale)
        self.assertEqual(got.shape, x.shape)
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_allclose(got.astype(np.float64), want, rtol=1e-5, atol=1e-5)

    def test_neox_full_rotary_gpu(self):
        self._check((4, 3, 16), [0, 1, 5, 9], style="neox", seed=10)

    def test_standard_full_rotary_gpu(self):
        self._check((4, 3, 16), [0, 2, 6, 13], style="standard", seed=11)

    def test_rotary_wider_than_workgroup_multi_pass(self):
        self._check((2, 2, 192), [0, 3], rdim=192, style="neox", seed=12)

    def test_partial_rotary_tail_copied(self):
        self._check((3, 2, 128), [0, 4, 8], rdim=96, style="neox", seed=13)
        self._check((3, 2, 128), [0, 4, 8], rdim=96, style="standard", seed=14)

    def test_2d_tokens_single_head(self):
        self._check((5, 32), [0, 1, 2, 3, 4], style="standard", seed=15)

    def test_mscale_applied_on_gpu(self):
        self._check((2, 1, 8), [0, 7], style="neox", mscale=1.25, seed=16)

    def test_position_zero_identity_on_gpu(self):
        rng = np.random.default_rng(17)
        x = rng.standard_normal((1, 2, 32)).astype(np.float32)
        cos, sin = rope.cos_sin_tables([0], 32)
        for style in ("standard", "neox"):
            got = self.kernel(x, cos, sin, style=style)
            np.testing.assert_allclose(got, x, atol=1e-6)


class MainTests(unittest.TestCase):
    def test_main_prints_token(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = rope.main()
        self.assertEqual(rc, 0)
        self.assertIn("ATLAS3-043-R2_OK", buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-043-R2_OK")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
