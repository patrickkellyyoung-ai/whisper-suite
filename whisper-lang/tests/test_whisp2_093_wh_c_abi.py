"""Tests for whisper_lang/swarm_sdk/wh_c_abi.py (WHISP2-093-R2).

Builds real shared libraries with rustc and calls them through ctypes. Covers
export parsing and its rejections, operator precedence, truncating division and
remainder, division by zero returning 0, two's-complement wrap on overflow, the
generated header, and a seeded randomized comparison of native results against
the Python reference over several expressions.

Run:  python -I tests\\test_whisp2_093_wh_c_abi.py   (prints WHISP2-093-R2 PASS)
"""
from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "whisper_lang" / "swarm_sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

import wh_c_abi as abi  # noqa: E402


def wh(body: str) -> str:
    return "@export\n" + body


class ParseTests(unittest.TestCase):
    def test_parses_exports_and_ignores_plain_functions(self):
        src = ("fn helper(x: i64) -> i64:\n    return x\n\n"
               + wh("fn add(a: i64, b: i64) -> i64:\n    return a + b\n"))
        exports = abi.parse_exports(src)
        self.assertEqual([e.name for e in exports], ["add"])
        self.assertEqual(exports[0].params, ("a", "b"))

    def test_rejects_non_i64_types(self):
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn f(a: f64) -> i64:\n    return a\n"))
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn f(a: i64) -> str:\n    return a\n"))

    def test_body_must_be_one_return(self):
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn f(a: i64) -> i64:\n    let x = a\n    return x\n"))
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn f(a: i64) -> i64:\n    a + 1\n"))

    def test_unknown_names_and_calls_rejected(self):
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn f(a: i64) -> i64:\n    return a + b\n"))
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn f(a: i64) -> i64:\n    return g(a)\n"))

    def test_reserved_and_generated_names_rejected(self):
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn match(a: i64) -> i64:\n    return a\n"))
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn wh_add(a: i64) -> i64:\n    return a\n"))

    def test_duplicate_export_rejected(self):
        src = wh("fn f(a: i64) -> i64:\n    return a\n") + wh("fn f(a: i64) -> i64:\n    return a\n")
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(src)

    def test_export_without_function_rejected(self):
        with self.assertRaises(abi.ExportError):
            abi.parse_exports("@export\nlet x = 1\n")

    def test_no_exports_rejected(self):
        with self.assertRaises(abi.ExportError):
            abi.parse_exports("fn f(a: i64) -> i64:\n    return a\n")

    def test_literal_out_of_range_rejected(self):
        with self.assertRaises(abi.ExportError):
            abi.parse_exports(wh("fn f() -> i64:\n    return 9223372036854775808\n"))

    def test_bad_expression_syntax_rejected(self):
        for body in ("a +", "(a + 1", "a $ 1", "a a"):
            with self.assertRaises(abi.ExportError, msg=body):
                abi.parse_exports(wh(f"fn f(a: i64) -> i64:\n    return {body}\n"))


class PrecedenceTests(unittest.TestCase):
    def evaluate(self, expr, **env):
        tree = abi.parse_expression(expr, tuple(env))
        return abi.evaluate(tree, env)

    def test_multiplication_binds_tighter_than_addition(self):
        self.assertEqual(self.evaluate("a + b * 2", a=1, b=3), 7)

    def test_parentheses_override_precedence(self):
        self.assertEqual(self.evaluate("(a + b) * 2", a=1, b=3), 8)

    def test_left_associative_subtraction_and_division(self):
        self.assertEqual(self.evaluate("a - b - c", a=10, b=3, c=2), 5)
        self.assertEqual(self.evaluate("a / b / c", a=100, b=5, c=2), 10)

    def test_unary_minus_on_atoms(self):
        self.assertEqual(self.evaluate("-a * 3", a=2), -6)
        self.assertEqual(self.evaluate("a - -3", a=1), 4)


class SemanticsTests(unittest.TestCase):
    def test_division_truncates_toward_zero(self):
        self.assertEqual(abi.evaluate(abi.parse_expression("a / b", ("a", "b")), {"a": -7, "b": 2}), -3)
        self.assertEqual(abi.evaluate(abi.parse_expression("a / b", ("a", "b")), {"a": 7, "b": -2}), -3)

    def test_remainder_takes_sign_of_dividend(self):
        self.assertEqual(abi.evaluate(abi.parse_expression("a % b", ("a", "b")), {"a": -7, "b": 2}), -1)
        self.assertEqual(abi.evaluate(abi.parse_expression("a % b", ("a", "b")), {"a": 7, "b": -2}), 1)

    def test_division_by_zero_is_zero(self):
        self.assertEqual(abi.evaluate(abi.parse_expression("a / b", ("a", "b")), {"a": 9, "b": 0}), 0)
        self.assertEqual(abi.evaluate(abi.parse_expression("a % b", ("a", "b")), {"a": 9, "b": 0}), 0)

    def test_overflow_wraps(self):
        big = abi.I64_MAX
        self.assertEqual(abi.evaluate(abi.parse_expression("a + 1", ("a",)), {"a": big}), abi.I64_MIN)

    def test_min_divided_by_minus_one_wraps(self):
        self.assertEqual(abi.evaluate(abi.parse_expression("a / b", ("a", "b")),
                                      {"a": abi.I64_MIN, "b": -1}), abi.I64_MIN)


class HeaderAndRustTests(unittest.TestCase):
    def setUp(self):
        self.exports = abi.parse_exports(
            wh("fn add(a: i64, b: i64) -> i64:\n    return a + b\n")
            + wh("fn zero() -> i64:\n    return 0\n"))

    def test_header_declares_each_export_with_c_types(self):
        header = abi.emit_header(self.exports)
        self.assertIn("int64_t add(int64_t a, int64_t b);", header)
        self.assertIn("int64_t zero(void);", header)
        self.assertIn("#include <stdint.h>", header)
        self.assertIn('extern "C"', header)

    def test_rust_wrappers_are_no_mangle_extern_c(self):
        rust = abi.emit_rust(self.exports)
        self.assertIn('#[no_mangle]\npub extern "C" fn add(a: i64, b: i64) -> i64', rust)
        self.assertIn("wh_add(a, b)", rust)

    def test_build_fails_cleanly_without_rustc(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with self.assertRaises(abi.BuildError):
                abi.build(wh("fn f(a: i64) -> i64:\n    return a\n"), tmp,
                          rustc=str(Path(tmp) / "no-such-rustc.exe"))

    def test_build_reports_rustc_errors(self):
        # A deliberately broken Rust source makes rustc fail; the error must surface.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            fake = Path(tmp) / "fake_rustc.py"
            fake.write_text("import sys\nsys.stderr.write('error: boom\\n')\nsys.exit(1)\n",
                            encoding="utf-8")
            with self.assertRaises(abi.BuildError) as ctx:
                abi.build(wh("fn f(a: i64) -> i64:\n    return a\n"), tmp,
                          rustc=sys.executable)
            self.assertIn("rustc failed", str(ctx.exception))


class NativeCallTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.source = (
            wh("fn add(a: i64, b: i64) -> i64:\n    return a + b * 2\n")
            + wh("fn quotient(a: i64, b: i64) -> i64:\n    return a / b\n")
            + wh("fn remainder(a: i64, b: i64) -> i64:\n    return a % b\n")
            + wh("fn mixed(a: i64, b: i64) -> i64:\n    return (a - b) * -3 + a % b\n")
            + wh("fn constant() -> i64:\n    return 40 + 2\n")
        )
        cls.exports = abi.parse_exports(cls.source)
        built = abi.build(cls.source, cls._tmp.name)
        cls.table = abi.load(built.library, cls.exports)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_simple_calls(self):
        self.assertEqual(self.table["add"](1, 2), 5)
        self.assertEqual(self.table["constant"](), 42)

    def test_truncating_division_and_remainder_match_c(self):
        self.assertEqual(self.table["quotient"](-7, 2), -3)
        self.assertEqual(self.table["remainder"](-7, 2), -1)
        self.assertEqual(self.table["quotient"](7, -2), -3)
        self.assertEqual(self.table["remainder"](7, -2), 1)

    def test_division_by_zero_returns_zero_without_crashing(self):
        self.assertEqual(self.table["quotient"](9, 0), 0)
        self.assertEqual(self.table["remainder"](9, 0), 0)

    def test_overflow_wraps_across_the_boundary(self):
        self.assertEqual(self.table["add"](abi.I64_MAX, 0), abi.I64_MAX)
        # add is a + b * 2, so MAX + 1*2 wraps to MIN + 1.
        self.assertEqual(self.table["add"](abi.I64_MAX, 1), abi._wrap(abi.I64_MAX + 2))
        self.assertEqual(self.table["add"](abi.I64_MAX, 1), abi.I64_MIN + 1)
        self.assertEqual(self.table["quotient"](abi.I64_MIN, -1), abi.I64_MIN)

    def test_randomised_agreement_with_reference(self):
        rng = random.Random(93)
        cases = {
            "add": ("a + b * 2", ("a", "b")),
            "quotient": ("a / b", ("a", "b")),
            "remainder": ("a % b", ("a", "b")),
            "mixed": ("(a - b) * -3 + a % b", ("a", "b")),
        }
        for name, (expr, params) in cases.items():
            tree = abi.parse_expression(expr, params)
            for _ in range(300):
                a = rng.randint(-10 ** 9, 10 ** 9)
                b = rng.randint(-10 ** 4, 10 ** 4)
                want = abi.evaluate(tree, {"a": a, "b": b})
                got = self.table[name](a, b)
                self.assertEqual(got, want, msg=f"{name}({a}, {b})")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-093-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
