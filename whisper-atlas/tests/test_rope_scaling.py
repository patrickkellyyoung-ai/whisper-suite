"""ATLAS-396: RoPE scaling vs reference cos/sin tables at positions 0..32768 (and out to 128K).

Three independent checks of the same numbers:
  1. Hugging Face ``transformers.modeling_rope_utils`` (the oracle for inverse frequencies and the
     YaRN attention factor; skipped only if transformers is not installed),
  2. a scalar pure-Python float64 reference written per-band with ``math`` (no NumPy, different
     control flow) compared over EVERY position 0..32768 for all four schemes,
  3. hand-computed literals and algebraic properties (relative-position invariance, norm preservation).
"""
import contextlib
import io
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.arch import rope_scaling as rs  # noqa: E402
from atlas.arch.rope_scaling import RopeScaling, RopeScalingError  # noqa: E402

try:
    from transformers import LlamaConfig
    from transformers import modeling_rope_utils as hf_rope
    HAVE_HF = True
except Exception:  # noqa: BLE001
    HAVE_HF = False

L3 = RopeScaling(kind="llama3", factor=8.0, original_max_position=8192, low_freq_factor=1.0, high_freq_factor=4.0)
YARN4 = RopeScaling(kind="yarn", factor=4.0, original_max_position=32768)
LIN4 = RopeScaling(kind="linear", factor=4.0)


# --------------------------------------------------------------- independent scalar reference
def ref_inv_freq(i, dim, theta, s):
    """One band, scalar math only.  Mirrors the papers, not the module's vectorised structure."""
    base = theta ** (-(2.0 * i) / dim)
    if s.kind == "default":
        return base
    if s.kind == "linear":
        return base / s.factor
    if s.kind == "llama3":
        wavelen = 2.0 * math.pi / base
        low_wl = s.original_max_position / s.low_freq_factor
        high_wl = s.original_max_position / s.high_freq_factor
        if wavelen < high_wl:
            return base
        if wavelen > low_wl:
            return base / s.factor
        smooth = (s.original_max_position / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor)
        return (1.0 - smooth) * base / s.factor + smooth * base
    # yarn
    def corr(rot):
        return dim * math.log(s.original_max_position / (rot * 2 * math.pi)) / (2 * math.log(theta))
    lo, hi = corr(s.beta_fast), corr(s.beta_slow)
    if s.truncate:
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, dim - 1)
    if lo == hi:
        hi += 0.001
    ramp = min(1.0, max(0.0, (i - lo) / (hi - lo)))
    keep_extrapolated = 1.0 - ramp
    return (base / s.factor) * (1.0 - keep_extrapolated) + base * keep_extrapolated


def ref_att(s):
    if s.kind != "yarn":
        return 1.0
    if s.attention_factor is not None:
        return s.attention_factor
    m = lambda scale, k=1.0: 1.0 if scale <= 1 else 0.1 * k * math.log(scale) + 1.0  # noqa: E731
    if s.mscale is not None and s.mscale_all_dim is not None:
        return m(s.factor, s.mscale) / m(s.factor, s.mscale_all_dim)
    return m(s.factor)


def hf_inv(kind, head_dim, theta, **params):
    cfg = LlamaConfig(hidden_size=head_dim * 4, num_attention_heads=4, head_dim=head_dim,
                      max_position_embeddings=params.pop("max_position_embeddings", 131072),
                      rope_parameters={"rope_type": kind, "rope_theta": theta, **params})
    inv, att = hf_rope.ROPE_INIT_FUNCTIONS[kind](cfg, "cpu")
    return inv.double().numpy(), float(att)


@unittest.skipUnless(HAVE_HF, "transformers not installed")
class HuggingFaceOracleTests(unittest.TestCase):
    def check(self, scaling, kind, dim, theta, **params):
        inv, att = hf_inv(kind, dim, theta, **params)
        mine = rs.inv_frequencies(dim, theta, scaling)
        np.testing.assert_allclose(mine, inv, rtol=3e-6, atol=0)  # HF computes in float32
        self.assertAlmostEqual(rs.yarn_attention_factor(scaling), att, places=6)

    def test_llama3_matches_hf_for_several_shapes(self):
        for dim, theta in ((64, 10000.0), (128, 500000.0), (96, 1e6)):
            self.check(L3, "llama3", dim, theta, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                       original_max_position_embeddings=8192)
        s = RopeScaling(kind="llama3", factor=32.0, original_max_position=8192, low_freq_factor=1.0, high_freq_factor=4.0)
        self.check(s, "llama3", 64, 500000.0, factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0,
                   original_max_position_embeddings=8192)

    def test_linear_matches_hf(self):
        for f in (1.0, 2.0, 4.0, 16.0):
            self.check(RopeScaling(kind="linear", factor=f), "linear", 128, 10000.0, factor=f)

    def test_yarn_matches_hf_default_and_custom_betas(self):
        for dim, theta, f, orig in ((128, 1e6, 4.0, 32768), (64, 10000.0, 8.0, 4096), (128, 500000.0, 2.0, 8192)):
            s = RopeScaling(kind="yarn", factor=f, original_max_position=orig)
            self.check(s, "yarn", dim, theta, factor=f, original_max_position_embeddings=orig)
        s = RopeScaling(kind="yarn", factor=4.0, original_max_position=4096, beta_fast=16.0, beta_slow=2.0)
        self.check(s, "yarn", 64, 10000.0, factor=4.0, original_max_position_embeddings=4096, beta_fast=16.0, beta_slow=2.0)

    def test_yarn_deepseek_mscale_pair_and_explicit_attention_factor(self):
        s = RopeScaling(kind="yarn", factor=40.0, original_max_position=4096, mscale=1.0, mscale_all_dim=0.707,
                        beta_fast=32.0, beta_slow=1.0)
        self.check(s, "yarn", 64, 10000.0, factor=40.0, original_max_position_embeddings=4096, mscale=1.0,
                   mscale_all_dim=0.707)
        s = RopeScaling(kind="yarn", factor=4.0, original_max_position=4096, attention_factor=1.25)
        self.check(s, "yarn", 64, 10000.0, factor=4.0, original_max_position_embeddings=4096, attention_factor=1.25)

    def test_yarn_without_truncate_matches_hf(self):
        s = RopeScaling(kind="yarn", factor=4.0, original_max_position=4096, truncate=False)
        self.check(s, "yarn", 64, 10000.0, factor=4.0, original_max_position_embeddings=4096, truncate=False)


class ReferenceTableTests(unittest.TestCase):
    """cos/sin tables vs the scalar float64 reference at EVERY position 0..32768."""

    def table_check(self, scaling, dim=64, theta=10000.0, n=32769):
        inv = [ref_inv_freq(i, dim, theta, scaling) for i in range(dim // 2)]
        att = ref_att(scaling)
        cos, sin = rs.rope_tables(n, dim, theta, scaling, dtype=np.float64)
        self.assertEqual(cos.shape, (n, dim // 2))
        ref_cos = np.empty((n, dim // 2))
        ref_sin = np.empty((n, dim // 2))
        for p in range(n):
            for i, f in enumerate(inv):
                a = p * f
                ref_cos[p, i] = math.cos(a) * att
                ref_sin[p, i] = math.sin(a) * att
        # 1 ULP of float64 in inv_freq (1/x**e vs x**-e) times position 32768 is ~4e-12 rad of phase,
        # so 1e-10 is the tight-but-honest bound here; float32 table rounding is ~6e-8, 500x looser.
        np.testing.assert_allclose(cos, ref_cos, rtol=0, atol=1e-10)
        np.testing.assert_allclose(sin, ref_sin, rtol=0, atol=1e-10)
        return cos, sin

    def test_default(self):
        self.table_check(RopeScaling())

    def test_linear(self):
        self.table_check(LIN4)

    def test_llama3(self):
        self.table_check(RopeScaling(kind="llama3", factor=8.0, original_max_position=8192))

    def test_yarn_with_attention_factor_applied_to_tables(self):
        cos, sin = self.table_check(RopeScaling(kind="yarn", factor=4.0, original_max_position=8192))
        self.assertAlmostEqual(float(cos[0, 0]), 0.1 * math.log(4.0) + 1.0, places=12)
        self.assertEqual(float(sin[0, 0]), 0.0)

    def test_float32_tables_stay_within_float32_rounding_of_float64(self):
        c64, s64 = rs.rope_tables(32769, 64, 500000.0, L3, dtype=np.float64)
        c32, s32 = rs.rope_tables(32769, 64, 500000.0, L3, dtype=np.float32)
        self.assertEqual(c32.dtype, np.float32)
        np.testing.assert_allclose(c32, c64, rtol=0, atol=1.2e-7)
        np.testing.assert_allclose(s32, s64, rtol=0, atol=1.2e-7)

    def test_128k_context_tables_are_finite_and_correct_at_the_far_end(self):
        n = 131072
        cos, sin = rs.rope_tables(n, 128, 500000.0, L3, dtype=np.float32)
        self.assertEqual(cos.shape, (n, 64))
        self.assertTrue(np.isfinite(cos).all() and np.isfinite(sin).all())
        inv = [ref_inv_freq(i, 128, 500000.0, L3) for i in range(64)]
        p = n - 1
        for i in (0, 10, 31, 63):
            self.assertAlmostEqual(float(cos[p, i]), math.cos(p * inv[i]), places=5)
            self.assertAlmostEqual(float(sin[p, i]), math.sin(p * inv[i]), places=5)
        np.testing.assert_allclose(cos ** 2 + sin ** 2, 1.0, atol=2e-6)


class GoldenAndPropertyTests(unittest.TestCase):
    def test_hand_computed_default_and_linear(self):
        np.testing.assert_allclose(rs.inv_frequencies(4, 10000.0), [1.0, 0.01], rtol=1e-15)
        np.testing.assert_allclose(rs.inv_frequencies(4, 10000.0, LIN4), [0.25, 0.0025], rtol=1e-15)
        cos, sin = rs.rope_tables(5, 4, 10000.0, dtype=np.float64)
        self.assertAlmostEqual(cos[3, 0], math.cos(3.0), places=15)
        self.assertAlmostEqual(sin[3, 1], math.sin(0.03), places=15)

    def test_position_zero_is_identity_rotation(self):
        for s in (RopeScaling(), LIN4, L3, YARN4):
            cos, sin = rs.rope_tables(1, 64, 10000.0, s, dtype=np.float64)
            att = rs.yarn_attention_factor(s)
            np.testing.assert_allclose(cos[0], att)
            np.testing.assert_allclose(sin[0], 0.0, atol=0)

    def test_llama3_bands(self):
        d = 128
        inv = rs.inv_frequencies(d, 500000.0, L3)
        base = rs.inv_frequencies(d, 500000.0)
        ratio = inv / base
        wavelen = 2 * np.pi / base
        self.assertTrue(np.all(ratio[wavelen < 8192 / 4.0] == 1.0))  # high frequency untouched
        np.testing.assert_allclose(ratio[wavelen > 8192 / 1.0], 1 / 8.0, rtol=1e-12)  # low frequency / factor
        mid = (wavelen >= 8192 / 4.0) & (wavelen <= 8192.0)
        self.assertTrue(mid.any())
        self.assertTrue(np.all((ratio[mid] > 1 / 8.0 - 1e-12) & (ratio[mid] < 1.0 + 1e-12)))
        self.assertTrue(np.all(np.diff(inv) < 0))  # still strictly decreasing across bands

    def test_yarn_extremes_and_attention_factor_literals(self):
        inv = rs.inv_frequencies(128, 1e6, YARN4)
        base = rs.inv_frequencies(128, 1e6)
        self.assertEqual(inv[0], base[0])  # highest frequency fully extrapolated
        self.assertAlmostEqual(inv[-1] / base[-1], 0.25, places=12)  # lowest fully interpolated
        self.assertAlmostEqual(rs.yarn_attention_factor(YARN4), 1.1386294361119892, places=12)
        one = RopeScaling(kind="yarn", factor=1.0, original_max_position=4096)
        self.assertEqual(rs.yarn_attention_factor(one), 1.0)
        eq = RopeScaling(kind="yarn", factor=8.0, original_max_position=4096, mscale=0.7, mscale_all_dim=0.7)
        self.assertAlmostEqual(rs.yarn_attention_factor(eq), 1.0, places=15)
        self.assertEqual(rs.yarn_attention_factor(L3), 1.0)

    def test_scaled_schemes_never_raise_frequency_and_extend_wavelength(self):
        base = rs.inv_frequencies(128, 500000.0)
        for s in (LIN4, L3, RopeScaling(kind="yarn", factor=4.0, original_max_position=8192)):
            inv = rs.inv_frequencies(128, 500000.0, s)
            self.assertTrue(np.all(inv <= base * (1 + 1e-12)), s.kind)
            self.assertTrue(np.all(inv > 0))

    def test_relative_position_invariance_both_layouts(self):
        rng = np.random.default_rng(3)
        d, n = 32, 40
        q0, k0 = rng.standard_normal(d), rng.standard_normal(d)
        for s in (RopeScaling(), L3):
            cos, sin = rs.rope_tables(n, d, 10000.0, s, dtype=np.float64)
            for inter in (False, True):
                q = rs.apply_rope(np.tile(q0, (n, 1)), cos, sin, interleaved=inter)
                k = rs.apply_rope(np.tile(k0, (n, 1)), cos, sin, interleaved=inter)
                for delta in (0, 1, 7):
                    dots = [float(q[m] @ k[m - delta]) for m in range(delta + 2, n)]
                    np.testing.assert_allclose(dots, dots[0], rtol=1e-9, atol=1e-9)

    def test_rotation_preserves_norm_times_attention_factor(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((50, 64))
        for s in (RopeScaling(), YARN4):
            cos, sin = rs.rope_tables(50, 64, 10000.0, s, dtype=np.float64)
            att = rs.yarn_attention_factor(s)
            for inter in (False, True):
                y = rs.apply_rope(x, cos, sin, interleaved=inter)
                np.testing.assert_allclose(np.linalg.norm(y, axis=-1), att * np.linalg.norm(x, axis=-1), rtol=1e-12)

    def test_interleaved_and_half_layouts_are_the_same_rotation_permuted(self):
        rng = np.random.default_rng(5)
        d = 16
        x = rng.standard_normal((9, d))
        cos, sin = rs.rope_tables(9, d, 10000.0, dtype=np.float64)
        perm = np.concatenate([np.arange(0, d, 2), np.arange(1, d, 2)])  # interleaved -> half layout
        a = rs.apply_rope(x[:, perm], cos, sin, interleaved=False)
        b = rs.apply_rope(x, cos, sin, interleaved=True)[:, perm]
        np.testing.assert_allclose(a, b, atol=1e-12)

    def test_partial_rotary_passes_the_tail_through_untouched(self):
        rng = np.random.default_rng(6)
        x = rng.standard_normal((2, 6, 32))  # [heads, seq, head_dim]
        cos, sin = rs.rope_tables(6, 8, 10000.0, dtype=np.float64)
        y = rs.apply_rope(x, cos, sin)
        np.testing.assert_array_equal(y[..., 8:], x[..., 8:])
        self.assertFalse(np.allclose(y[:, 1:, :8], x[:, 1:, :8]))
        np.testing.assert_allclose(y[:, 0, :8], x[:, 0, :8])  # position 0 rotates by zero

    def test_apply_keeps_dtype_and_matches_expand_full_formula(self):
        x = np.random.default_rng(7).standard_normal((5, 8)).astype(np.float32)
        cos, sin = rs.rope_tables(5, 8, 10000.0, dtype=np.float64)
        y = rs.apply_rope(x, cos, sin)
        self.assertEqual(y.dtype, np.float32)
        full_c, full_s = rs.expand_full(cos), rs.expand_full(sin)
        rot = np.concatenate([-x[:, 4:], x[:, :4]], axis=-1)
        np.testing.assert_allclose(y, x * full_c + rot * full_s, atol=1e-6)


class ChunkingTests(unittest.TestCase):
    def test_chunks_reassemble_to_the_full_table_bit_for_bit(self):
        full_c, full_s = rs.rope_tables(10000, 64, 500000.0, L3, dtype=np.float64)
        cs, ss, starts = [], [], []
        for start, c, s in rs.iter_rope_tables(10000, 64, 500000.0, L3, chunk=3333, dtype=np.float64):
            cs.append(c), ss.append(s), starts.append(start)
        self.assertEqual(starts, [0, 3333, 6666, 9999])
        np.testing.assert_array_equal(np.concatenate(cs), full_c)
        np.testing.assert_array_equal(np.concatenate(ss), full_s)

    def test_start_offset_equals_slice(self):
        c, s = rs.rope_tables(100, 32, 10000.0, YARN4, dtype=np.float64)
        c2, s2 = rs.rope_tables(30, 32, 10000.0, YARN4, start=70, dtype=np.float64)
        np.testing.assert_array_equal(c[70:], c2)
        np.testing.assert_array_equal(s[70:], s2)

    def test_empty_and_bad_chunk(self):
        self.assertEqual(rs.rope_tables(0, 8, 10000.0)[0].shape, (0, 4))
        with self.assertRaises(RopeScalingError):
            list(rs.iter_rope_tables(10, 8, 10000.0, chunk=0))


class ConfigParsingTests(unittest.TestCase):
    def test_hf_blocks(self):
        self.assertEqual(RopeScaling.from_hf(None), RopeScaling())
        self.assertEqual(RopeScaling.from_hf({}), RopeScaling())
        self.assertEqual(RopeScaling.from_hf({"rope_scaling": None}), RopeScaling())
        s = RopeScaling.from_hf({"rope_scaling": {"type": "linear", "factor": 2.0}})
        self.assertEqual((s.kind, s.factor), ("linear", 2.0))
        s = RopeScaling.from_hf({"rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                                  "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}})
        self.assertEqual(s, L3)
        s2 = RopeScaling.from_hf({"rope_parameters": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                                      "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}})
        self.assertEqual(s2, L3)
        self.assertEqual(RopeScaling.from_hf({"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 8192}).kind, "llama3")

    def test_qwen_style_yarn_derives_factor_from_context_lengths(self):
        s = RopeScaling.from_hf({"max_position_embeddings": 131072,
                                 "rope_scaling": {"type": "yarn", "original_max_position_embeddings": 32768}})
        self.assertEqual((s.kind, s.factor, s.original_max_position), ("yarn", 4.0, 32768))
        s = RopeScaling.from_hf({"max_position_embeddings": 4096, "rope_scaling": {"type": "yarn", "factor": 2.0}})
        self.assertEqual(s.original_max_position, 4096)

    def test_hf_parsed_config_reproduces_hf_oracle(self):
        if not HAVE_HF:
            self.skipTest("transformers not installed")
        block = {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
        s = RopeScaling.from_hf({"rope_scaling": block})
        inv, att = hf_inv("yarn", 128, 1e6, factor=4.0, original_max_position_embeddings=32768)
        np.testing.assert_allclose(rs.inv_frequencies(128, 1e6, s), inv, rtol=3e-6)
        self.assertAlmostEqual(rs.yarn_attention_factor(s), att, places=6)

    def test_unsupported_and_incomplete_hf_configs(self):
        for block in ({"rope_type": "dynamic", "factor": 2.0}, {"type": "longrope", "factor": 2.0},
                      {"type": "mystery"}, {"type": "linear"}, {"type": "llama3", "factor": 8.0},
                      {"type": "yarn", "factor": 4.0}, {"type": "linear", "factor": "big"},
                      {"type": "linear", "factor": True}, {"type": "linear", "factor": float("nan")}):
            with self.assertRaises(RopeScalingError, msg=str(block)):
                RopeScaling.from_hf({"rope_scaling": block})
        for malformed in ({"rope_parameters": [1]}, {"rope_scaling": "linear"}, {"rope_scaling": 7}):
            with self.assertRaises(RopeScalingError, msg=str(malformed)):
                RopeScaling.from_hf(malformed)

    def test_gguf_metadata(self):
        meta = {"general.architecture": "llama", "llama.rope.scaling.type": "yarn", "llama.rope.scaling.factor": 4.0,
                "llama.rope.scaling.original_context_length": 32768, "llama.rope.scaling.yarn_beta_fast": 16.0}
        s = RopeScaling.from_gguf(meta)
        self.assertEqual((s.kind, s.factor, s.original_max_position, s.beta_fast), ("yarn", 4.0, 32768, 16.0))
        self.assertEqual(RopeScaling.from_gguf({"general.architecture": "qwen2"}), RopeScaling())
        self.assertEqual(RopeScaling.from_gguf({"general.architecture": "llama", "llama.rope.scaling.type": "none"}), RopeScaling())
        l3 = RopeScaling.from_gguf({"general.architecture": "llama", "llama.rope.scaling.type": "llama3",
                                    "llama.rope.scaling.factor": 8.0, "llama.rope.scaling.original_context_length": 8192})
        self.assertEqual(l3, L3)
        ds = RopeScaling.from_gguf({"general.architecture": "deepseek2", "deepseek2.rope.scaling.type": "yarn",
                                    "deepseek2.rope.scaling.factor": 40.0, "deepseek2.rope.scaling.original_context_length": 4096,
                                    "deepseek2.rope.scaling.yarn_log_multiplier": 0.0707})
        self.assertAlmostEqual(ds.mscale_all_dim, 0.707, places=9)
        self.assertEqual(RopeScaling.from_gguf({"deepseek2.rope.scaling.type": "none"}, arch="deepseek2"), RopeScaling())

    def test_bad_gguf_metadata(self):
        for meta in ({}, {"general.architecture": ""},
                     {"general.architecture": "llama", "llama.rope.scaling.type": "longrope"},
                     {"general.architecture": "llama", "llama.rope.scaling.type": "linear"},
                     {"general.architecture": "llama", "llama.rope.scaling.type": "yarn", "llama.rope.scaling.factor": 4.0}):
            with self.assertRaises(RopeScalingError, msg=str(meta)):
                RopeScaling.from_gguf(meta)


class ValidationTests(unittest.TestCase):
    def test_bad_scaling_objects(self):
        bad = [dict(kind="exotic"), dict(kind="linear", factor=0.5), dict(kind="linear", factor=0.0),
               dict(kind="llama3", factor=8.0), dict(kind="llama3", factor=8.0, original_max_position=0),
               dict(kind="llama3", factor=8.0, original_max_position=8192, low_freq_factor=4.0, high_freq_factor=1.0),
               dict(kind="yarn", factor=4.0, original_max_position=4096, beta_fast=1.0, beta_slow=32.0),
               dict(kind="yarn", factor=-1.0, original_max_position=4096)]
        for kw in bad:
            with self.assertRaises(RopeScalingError, msg=str(kw)):
                RopeScaling(**kw)

    def test_bad_table_arguments(self):
        for d in (0, 3, -2, 7.0, True, None):
            with self.assertRaises(RopeScalingError, msg=repr(d)):
                rs.inv_frequencies(d, 10000.0)
        for th in (0, -1.0, float("inf"), float("nan"), "1e4"):
            with self.assertRaises(RopeScalingError, msg=repr(th)):
                rs.inv_frequencies(8, th)
        with self.assertRaises(RopeScalingError):
            rs.rope_tables(-1, 8, 10000.0)
        with self.assertRaises(RopeScalingError):
            rs.rope_tables(4, 8, 10000.0, start=-1)
        with self.assertRaises(RopeScalingError):
            rs.rope_tables(4, 8, 10000.0, dtype=np.int32)

    def test_bad_apply_arguments(self):
        cos, sin = rs.rope_tables(5, 8, 10000.0)
        with self.assertRaises(RopeScalingError):
            rs.apply_rope(np.zeros((5, 4)), cos, sin)  # head_dim smaller than rot_dim
        with self.assertRaises(RopeScalingError):
            rs.apply_rope(np.zeros((6, 8)), cos, sin)  # wrong sequence length
        with self.assertRaises(RopeScalingError):
            rs.apply_rope(np.zeros((5, 8)), cos, sin[:, :2])


class CliTests(unittest.TestCase):
    def test_describe_and_main(self):
        d = rs.describe(L3, 128, 500000.0)
        self.assertEqual(d["bands_total"], 64)
        self.assertAlmostEqual(d["min_ratio"], 0.125, places=12)
        json.dumps(d)
        json.dumps(L3.to_dict())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(rs.main([]), 0)
            self.assertEqual(rs.main([json.dumps({"rope_scaling": {"type": "linear", "factor": 2.0}}), "64", "10000"]), 0)
        self.assertIn(rs.PASS_TOKEN, buf.getvalue())
        self.assertIn('"kind": "linear"', buf.getvalue())


if __name__ == "__main__":
    unittest.main()
