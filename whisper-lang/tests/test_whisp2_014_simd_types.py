"""Tests for SIMD vec4f/vec8f primitives and LLVM/C lowering (WHISP2-014)."""

import math
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.v2_ai import simd_types as st  # noqa: E402
from whisper_lang.v2_ai.simd_types import (  # noqa: E402
    Expr,
    SimdProgram,
    SimdTypeError,
    Vec4f,
    Vec8f,
    lower_to_c,
    lower_to_llvm,
    simd_clamp,
    simd_dot,
    simd_fma,
    simd_max,
    simd_min,
    simd_sum,
)


class VecBasicsTests(unittest.TestCase):
    def test_construction_splat_zeros_ones_and_accessors(self):
        v = Vec4f(1, 2, 3, 4)
        self.assertEqual(v.lanes, (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(len(v), 4)
        self.assertEqual(v.width, 4)
        self.assertEqual(v[2], 3.0)
        self.assertEqual(list(v), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(Vec4f.splat(2.5), Vec4f(2.5, 2.5, 2.5, 2.5))
        self.assertEqual(Vec4f.zeros(), Vec4f(0, 0, 0, 0))
        self.assertEqual(Vec4f.ones(), Vec4f(1, 1, 1, 1))
        self.assertEqual(Vec4f([5, 6, 7, 8]), Vec4f(5, 6, 7, 8))
        self.assertEqual(Vec4f.from_iterable(range(4)), Vec4f(0, 1, 2, 3))
        w = Vec8f(*range(8))
        self.assertEqual(w.width, 8)
        self.assertEqual(w[7], 7.0)
        self.assertIn("Vec8f(", repr(w))

    def test_wrong_lane_count_and_bad_lanes_rejected(self):
        with self.assertRaises(SimdTypeError):
            Vec4f(1, 2, 3)
        with self.assertRaises(SimdTypeError):
            Vec8f(*range(4))
        with self.assertRaises(SimdTypeError):
            Vec4f(1, "x", 3, 4)
        with self.assertRaises(SimdTypeError):
            Vec4f(1, True, 3, 4)
        with self.assertRaises(SimdTypeError):
            Vec4f.from_iterable([1, 2])

    def test_arithmetic_vec_vec_and_scalar_broadcast_both_widths(self):
        a = Vec4f(1, 2, 4, 8)
        b = Vec4f(2, 2, 2, 2)
        self.assertEqual(a + b, Vec4f(3, 4, 6, 10))
        self.assertEqual(a - b, Vec4f(-1, 0, 2, 6))
        self.assertEqual(a * b, Vec4f(2, 4, 8, 16))
        self.assertEqual(a / b, Vec4f(0.5, 1, 2, 4))
        self.assertEqual(a + 1, Vec4f(2, 3, 5, 9))
        self.assertEqual(10 - a, Vec4f(9, 8, 6, 2))
        self.assertEqual(2 * a, Vec4f(2, 4, 8, 16))
        self.assertEqual(16 / a, Vec4f(16, 8, 4, 2))
        self.assertEqual(-a, Vec4f(-1, -2, -4, -8))
        self.assertEqual(abs(-a), a)
        w = Vec8f(*range(1, 9))
        self.assertEqual(w * 2, Vec8f(2, 4, 6, 8, 10, 12, 14, 16))
        self.assertEqual(1 / w, Vec8f(*[1 / i for i in range(1, 9)]))

    def test_width_mismatch_and_bad_operand_rejected(self):
        with self.assertRaises(SimdTypeError) as cm:
            Vec4f.ones() + Vec8f.ones()
        self.assertIn("Vec4f", str(cm.exception))
        with self.assertRaises(SimdTypeError):
            Vec4f.ones() * "nope"

    def test_ieee_division_edge_semantics(self):
        v = Vec4f(1.0, -1.0, 0.0, 4.0) / Vec4f(0.0, 0.0, 0.0, 2.0)
        self.assertEqual(v[0], math.inf)
        self.assertEqual(v[1], -math.inf)
        self.assertTrue(math.isnan(v[2]))
        self.assertEqual(v[3], 2.0)
        self.assertEqual(Vec4f(1, 1, 1, 1) / 0.0, Vec4f.splat(math.inf))

    def test_sqrt_and_rsqrt_accuracy_and_edges(self):
        v = Vec4f(4, 9, 0, -1).sqrt()
        self.assertEqual(v[0], 2.0)
        self.assertEqual(v[1], 3.0)
        self.assertEqual(v[2], 0.0)
        self.assertTrue(math.isnan(v[3]))
        r = Vec8f(1, 4, 16, 64, 0, -4, 100, 25).rsqrt()
        for got, want in zip(r.lanes[:4], [1.0, 0.5, 0.25, 0.125]):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(r[4], math.inf)
        self.assertTrue(math.isnan(r[5]))
        self.assertAlmostEqual(r[6], 0.1, places=12)
        self.assertAlmostEqual(r[7], 0.2, places=12)

    def test_fma_min_max_clamp_and_nan_semantics(self):
        a = Vec4f(2, 3, 4, 5)
        b = Vec4f(10, 20, 30, 40)
        c = Vec4f(1, 1, 1, 1)
        self.assertEqual(simd_fma(a, b, c), Vec4f(21, 61, 121, 201))
        self.assertEqual(simd_min(Vec4f(1, 5, 3, 2), Vec4f(2, 4, 3, 9)),
                         Vec4f(1, 4, 3, 2))
        self.assertEqual(simd_max(Vec4f(1, 5, 3, 2), Vec4f(2, 4, 3, 9)),
                         Vec4f(2, 5, 3, 9))
        # fmin/fmax ignore a single NaN.
        m = simd_min(Vec4f(float("nan"), 2, 3, float("nan")),
                     Vec4f(1, float("nan"), 3, float("nan")))
        self.assertEqual(m[0], 1.0)
        self.assertEqual(m[1], 2.0)
        self.assertEqual(m[2], 3.0)
        self.assertTrue(math.isnan(m[3]))
        cl = simd_clamp(Vec4f(-2, 0.5, 7, float("nan")), 0.0, 1.0)
        self.assertEqual(cl.lanes[:3], (0.0, 0.5, 1.0))
        self.assertTrue(math.isnan(cl[3]))
        self.assertEqual(Vec8f.splat(9).clamp(0, 5), Vec8f.splat(5))

    def test_dot_sum_norm2(self):
        a = Vec4f(1, 2, 3, 4)
        b = Vec4f(5, 6, 7, 8)
        self.assertEqual(simd_dot(a, b), 70.0)
        self.assertEqual(simd_sum(a), 10.0)
        self.assertEqual(a.norm2(), 30.0)
        self.assertEqual(simd_sum(Vec8f(*range(8))), 28.0)
        with self.assertRaises(SimdTypeError):
            a.dot(Vec8f.ones())
        with self.assertRaises(SimdTypeError):
            a.dot(2.0)

    def test_load_pack_little_endian_roundtrip(self):
        vals = (1.5, -2.25, 3.0, 4.125)
        raw = struct.pack("<4f", *vals)
        v = Vec4f.load(raw)
        self.assertEqual(v.lanes, vals)
        self.assertEqual(v.pack(), raw)
        padded = b"\x00" * 8 + raw
        self.assertEqual(Vec4f.load(padded, offset=8), v)
        w = Vec8f.splat(2.5)
        self.assertEqual(Vec8f.load(w.pack()), w)
        with self.assertRaises(SimdTypeError):
            Vec4f.load(raw[:12])
        with self.assertRaises(SimdTypeError):
            Vec4f.load(raw, offset=-1)
        with self.assertRaises(SimdTypeError):
            Vec8f.load(raw)  # needs 32 bytes


class ProgramLoweringTests(unittest.TestCase):
    def test_program_rejects_bad_widths_and_names(self):
        with self.assertRaises(SimdTypeError):
            SimdProgram(2)
        with self.assertRaises(SimdTypeError):
            SimdProgram(True)
        p = SimdProgram(4)
        for bad in ("1abc", "a b", "int", ""):
            with self.assertRaises(SimdTypeError):
                p.input(bad)
        a = p.input("a")
        with self.assertRaises(SimdTypeError):
            p.input("a")
        with self.assertRaises(SimdTypeError):
            p.const(float("nan"))
        with self.assertRaises(SimdTypeError):
            p.to_c(a, func_name="not valid")
        other = SimdProgram(4)
        with self.assertRaises(SimdTypeError):
            p.to_c(other.input("z"))

    def test_c_lowering_vec4_basic_ops(self):
        p = SimdProgram(4)
        a, b = p.input("a"), p.input("b")
        r = (a + b) * 2.0 - a / b
        src = p.to_c(r, func_name="mix4")
        self.assertIn("typedef float v4f __attribute__((vector_size(16)));", src)
        self.assertIn("void mix4(const float* in_a, const float* in_b, float* out) {", src)
        self.assertIn("v4f a;", src)
        self.assertIn("memcpy(&a, in_a, sizeof(a));", src)
        self.assertIn("v4f_splat(2.0f)", src)
        self.assertRegex(src, r"v4f _t\d+ = a \+ b;")
        self.assertRegex(src, r"v4f _t\d+ = _t\d+ \* _t\d+;")
        self.assertRegex(src, r"v4f _t\d+ = _t\d+ - _t\d+;")
        self.assertRegex(src, r"v4f _t\d+ = a / b;")
        self.assertIn("memcpy(out, &_t", src)
        self.assertEqual(lower_to_c(r, "mix4"), src)

    def test_c_lowering_helpers_for_sqrt_fma_min_max_clamp_sum(self):
        p = SimdProgram(8)
        a, b, c = p.input("x"), p.input("y"), p.input("z")
        v = (a.sqrt() + b.rsqrt() + abs(c) + simd_fma(a, b, c)
             + simd_min(a, b) + simd_max(b, c) + simd_clamp(a, b, c)) * 0.5
        src = p.to_c(v, func_name="heavy8")
        self.assertIn("__attribute__((vector_size(32)))", src)
        for helper in ("v8f_sqrt", "v8f_rsqrt", "v8f_abs", "v8f_fma",
                       "v8f_min", "v8f_max", "v8f_clamp", "v8f_splat"):
            self.assertIn(f"static inline v8f {helper}(", src)
        self.assertNotIn("v8f_sum", src)      # unused helper omitted
        self.assertIn("void heavy8(const float* in_x, const float* in_y, const float* in_z, float* out)", src)
        # dot/sum lower to mul + horizontal sum.
        d = a.dot(b)
        src2 = p.to_c(d, func_name="dot8")
        self.assertIn("float _t", src2)
        self.assertIn("= v8f_sum(", src2)
        self.assertIn("out[0] = _t", src2)

    def test_c_lowering_no_inputs_constant_program(self):
        p = SimdProgram(4)
        r = p.const(9.0).sqrt()
        src = p.to_c(r, func_name="k")
        self.assertIn("void k(float* out) {", src)
        self.assertIn("v4f_splat(9", src)
        self.assertIn("v4f_sqrt(", src)

    def test_llvm_lowering_vec4_ops_and_intrinsics(self):
        p = SimdProgram(4)
        a, b, c = p.input("a"), p.input("b"), p.input("c")
        r = ((a + b) * c).sqrt() + simd_fma(a, b, c) + abs(a) + simd_min(a, b)
        ir = p.to_llvm(r, func_name="kern4")
        self.assertIn("define <4 x float> @kern4(<4 x float> %a, <4 x float> %b, <4 x float> %c) {", ir)
        self.assertIn("entry:", ir)
        self.assertRegex(ir, r"%t\d+ = fadd <4 x float> %a, %b")
        self.assertRegex(ir, r"%t\d+ = fmul <4 x float> ")
        self.assertRegex(ir, r"call <4 x float> @llvm\.sqrt\.v4f32\(<4 x float> ")
        self.assertIn("call <4 x float> @llvm.fma.v4f32(", ir)
        self.assertIn("call <4 x float> @llvm.fabs.v4f32(", ir)
        self.assertIn("call <4 x float> @llvm.minnum.v4f32(", ir)
        self.assertIn("ret <4 x float> ", ir)
        for decl in ("declare <4 x float> @llvm.sqrt.v4f32(<4 x float>)",
                     "declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)",
                     "declare <4 x float> @llvm.fabs.v4f32(<4 x float>)",
                     "declare <4 x float> @llvm.minnum.v4f32(<4 x float>, <4 x float>)"):
            self.assertIn(decl, ir)
        self.assertEqual(lower_to_llvm(r, "kern4"), ir)

    def test_llvm_lowering_vec8_and_scalar_reductions(self):
        p = SimdProgram(8)
        a, b = p.input("a"), p.input("b")
        r = -(a * b).rsqrt() / 2.0
        ir = p.to_llvm(r, func_name="k8")
        self.assertIn("define <8 x float> @k8(<8 x float> %a, <8 x float> %b)", ir)
        self.assertIn("@llvm.sqrt.v8f32(<8 x float>", ir)
        self.assertIn("fdiv <8 x float> <float 1.000000000e+00", ir)
        self.assertIn("fneg <8 x float>", ir)
        dot_ir = p.to_llvm(a.dot(b), func_name="d8")
        self.assertIn("define float @d8(<8 x float> %a, <8 x float> %b)", dot_ir)
        self.assertIn("fmul <8 x float> %a, %b", dot_ir)
        self.assertIn(
            "call float @llvm.vector.reduce.fadd.v8f32(float -0.0, <8 x float> ",
            dot_ir)
        self.assertIn("declare float @llvm.vector.reduce.fadd.v8f32(float, <8 x float>)",
                      dot_ir)
        self.assertIn("ret float ", dot_ir)
        sum_ir = p.to_llvm(a.sum(), func_name="s8") + p.to_llvm(b.sum(), func_name="s9")
        self.assertEqual(sum_ir.count("@llvm.vector.reduce.fadd.v8f32("), 4)  # 2 calls + 2 decls

    def test_llvm_lowering_clamp_and_max(self):
        p = SimdProgram(4)
        a, lo, hi = p.input("x"), p.input("lo"), p.input("hi")
        r = simd_clamp(a, lo, hi) + simd_max(a, hi)
        ir = p.to_llvm(r, func_name="c4")
        self.assertIn("fcmp olt <4 x float> %x, %lo", ir)
        self.assertIn("select <4 x i1> ", ir)
        self.assertIn("fcmp ogt <4 x float> ", ir)
        self.assertIn("call <4 x float> @llvm.maxnum.v4f32(<4 x float> %x, <4 x float> %hi)", ir)
        self.assertIn("declare <4 x float> @llvm.maxnum.v4f32(<4 x float>, <4 x float>)", ir)

    def test_symbolic_scalar_result_cannot_be_reused_as_vector(self):
        p = SimdProgram(4)
        a = p.input("a")
        s = a.sum()
        with self.assertRaises(SimdTypeError):
            s + a
        with self.assertRaises(SimdTypeError):
            s.sqrt()
        with self.assertRaises(SimdTypeError):
            a.dot(s)
        with self.assertRaises(SimdTypeError):
            a + SimdProgram(4).input("b")

    def test_evaluate_interpreter_matches_runtime_primitives_both_widths(self):
        for width, cls in ((4, Vec4f), (8, Vec8f)):
            p = SimdProgram(width)
            a, b, c = p.input("a"), p.input("b"), p.input("c")
            r = (simd_fma(a, b, c).sqrt() + abs(a).clamp(0.0, 5.0)
                 - simd_max(b, 1.0))
            rr = r.rsqrt()
            inputs = {"a": cls.splat(4.0), "b": cls.splat(2.0), "c": cls.splat(0.5)}
            r_expect = (simd_fma(inputs["a"], inputs["b"], inputs["c"]).sqrt()
                        + simd_clamp(abs(inputs["a"]), 0.0, 5.0)
                        - simd_max(inputs["b"], 1.0))
            expect_vec = r_expect.rsqrt()
            self.assertEqual(p.evaluate(inputs, rr), expect_vec)
            self.assertAlmostEqual(p.evaluate(inputs, r.dot(a)), r_expect.dot(inputs["a"]))
            self.assertEqual(p.evaluate(inputs, a.sum()), inputs["a"].sum())

    def test_evaluate_rejects_missing_or_wrong_inputs(self):
        p = SimdProgram(4)
        a = p.input("a")
        with self.assertRaises(SimdTypeError):
            p.evaluate({}, a)
        with self.assertRaises(SimdTypeError):
            p.evaluate({"a": Vec8f.ones()}, a)
        with self.assertRaises(SimdTypeError):
            p.evaluate({"a": [1, 2, 3, 4]}, a)

    def test_module_token_and_pass_token(self):
        self.assertEqual(st.PASS_TOKEN, "WHISP2_014_OK")


if __name__ == "__main__":
    unittest.main()
