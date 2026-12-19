"""Tests for the .wh AST anti-stub / anti-assert(true) fraud detector (WHISP2-087)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.swarm_sdk import wh_fraud_check as fc  # noqa: E402


def rules(report):
    return report.rules()


class CleanCodeTests(unittest.TestCase):
    def test_real_function_is_clean(self):
        src = '''fn add(a: Int, b: Int) -> Int:
    let s = a + b
    assert(s >= a)
    return s
'''
        rep = fc.analyze_source(src, "add.wh")
        self.assertTrue(rep.is_clean, rep.to_dict())
        self.assertFalse(rep.is_fraud)
        self.assertEqual(rep.functions_checked, 1)
        self.assertEqual(rep.lines, 5)

    def test_branching_function_with_literal_returns_is_not_stub(self):
        src = '''fn classify(n: Int) -> Int:
    if n < 0:
        return -1
    elif n == 0:
        return 0
    else:
        return 1
'''
        rep = fc.analyze_source(src)
        self.assertTrue(rep.is_clean, rep.to_dict())

    def test_multiline_bracket_continuation_and_noop_free_body(self):
        src = '''fn combine(a: Int, b: Int) -> Int:
    let total = compute(
        a,
        b,
    )
    return total
'''
        rep = fc.analyze_source(src)
        self.assertTrue(rep.is_clean, rep.to_dict())

    def test_condition_with_unknown_variables_not_flagged(self):
        src = '''fn check(x: Int) -> Int:
    if x > 0:
        assert(x != 0)
        return x
    return 0
'''
        rep = fc.analyze_source(src)
        self.assertTrue(rep.is_clean, rep.to_dict())

    def test_todo_inside_string_literal_is_not_a_marker(self):
        src = '''fn label() -> str:
    let s = "TODO is just text here"
    return s
'''
        rep = fc.analyze_source(src)
        self.assertTrue(rep.is_clean, rep.to_dict())


class StubDetectionTests(unittest.TestCase):
    def test_empty_body(self):
        rep = fc.analyze_source("fn empty():\n\nfn other(x):\n    return x + 1\n")
        self.assertIn("empty-body", rules(rep))
        self.assertTrue(rep.is_fraud)

    def test_dotdotdot_and_pass_bodies_are_stub_body(self):
        for body in ("...", "pass"):
            rep = fc.analyze_source(f"fn f(x):\n    {body}\n")
            self.assertEqual(rules(rep), ["stub-body"], body)
            self.assertTrue(rep.is_fraud)

    def test_trivial_constant_returns_flagged(self):
        for ret in ("0", "none", "true", '""', "[]", "[1, 2]", "1 + 2", "-5"):
            rep = fc.analyze_source(f"fn f(x):\n    return {ret}\n")
            self.assertIn("trivial-return", rules(rep), ret)
            self.assertTrue(rep.is_fraud)

    def test_returning_parameter_expression_not_flagged(self):
        for ret in ("x", "x + 1", 'format(x)', "some_call(x)"):
            rep = fc.analyze_source(f"fn f(x):\n    return {ret}\n")
            self.assertFalse(rep.is_fraud, (ret, rep.to_dict()))

    def test_fake_pass_token_print_is_error_and_plain_print_is_warning(self):
        rep = fc.analyze_source('fn f():\n    print("WHISP2_087_OK")\n')
        self.assertIn("fake-output", rules(rep))
        self.assertTrue(rep.is_fraud)
        rep2 = fc.analyze_source('fn f():\n    print("hello")\n')
        self.assertIn("print-only-body", rules(rep2))
        self.assertFalse(rep2.is_fraud)
        self.assertEqual(len(rep2.warnings), 1)

    def test_not_implemented_panic_and_todo_identifier(self):
        rep = fc.analyze_source('fn f():\n    panic("not implemented yet")\n')
        self.assertIn("not-implemented", rules(rep))
        rep2 = fc.analyze_source("fn g():\n    unimplemented()\n")
        self.assertIn("not-implemented", rules(rep2))

    def test_comment_stub_markers_warn_for_hash_and_slash_comments(self):
        src = '''# TODO: fill this in later
// FIXME later
fn f(x):
    return x + 1
'''
        rep = fc.analyze_source(src)
        markers = [f for f in rep.findings if f.rule == "stub-marker"]
        self.assertEqual(len(markers), 2)
        self.assertEqual([m.line for m in markers], [1, 2])
        self.assertTrue(all(m.severity == "warning" for m in markers))
        self.assertFalse(rep.is_fraud)

    def test_noop_expression_statement_warns(self):
        src = '''fn f(x):
    42
    x
    return x + 1
'''
        rep = fc.analyze_source(src)
        noops = [f for f in rep.findings if f.rule == "noop-statement"]
        self.assertEqual(len(noops), 2)
        self.assertEqual([f.line for f in noops], [2, 3])
        self.assertFalse(rep.is_fraud)
        self.assertTrue(rep.warnings)


class AssertionFraudTests(unittest.TestCase):
    def test_assert_true_variants_flagged(self):
        for cond in ("true", "True", "1", "not false", "1 < 2", "2 > 1",
                     "(true)", "true or x", "true and true"):
            rep = fc.analyze_source(f"fn test_a(x):\n    assert({cond})\n")
            self.assertIn(rules(rep)[0], ("assert-true", "self-comparison"), (cond, rules(rep)))
            self.assertTrue(rep.is_fraud, cond)

    def test_debug_assert_and_statement_form_flagged(self):
        rep = fc.analyze_source("fn test_a():\n    debug_assert(true)\n")
        self.assertIn("assert-true", rules(rep))
        rep2 = fc.analyze_source("fn test_a():\n    assert true\n")
        self.assertIn("assert-true", rules(rep2))

    def test_self_comparison_and_equal_literal_comparison(self):
        for cond in ("x == x", "1 == 1", "a <= a", '"z" >= "z"'):
            rep = fc.analyze_source(f"fn test_a(x, a):\n    assert({cond})\n")
            self.assertIn("self-comparison", rules(rep), cond)
            self.assertTrue(rep.is_fraud)
        rep = fc.analyze_source("fn test_a(x):\n    assert(x != x)\n")
        self.assertIn("self-comparison", rules(rep))

    def test_constant_arithmetic_assert_true(self):
        src = "fn test_a():\n    assert((1 + 1) * 3 == 6)\n"
        rep = fc.analyze_source(src)
        self.assertIn("assert-true", rules(rep))

    def test_constant_false_assert_and_empty_assert(self):
        rep = fc.analyze_source("fn test_a(x):\n    assert(false)\n")
        self.assertIn("assert-false", rules(rep))
        rep2 = fc.analyze_source("fn test_a():\n    assert()\n")
        self.assertIn("assert-empty", rules(rep2))
        rep3 = fc.analyze_source("fn test_a(x):\n    assert(false and x)\n")
        self.assertIn("assert-false", rules(rep3))
        # `true and x` is not constant (depends on x) and must not be flagged.
        rep4 = fc.analyze_source("fn test_a(x):\n    assert(true and x)\n")
        self.assertTrue(rep4.is_clean, rep4.to_dict())

    def test_constant_if_condition_flagged_but_while_true_allowed(self):
        src = '''fn f(x):
    if true:
        return x
    elif x == x:
        return x
    return x + 1
'''
        rep = fc.analyze_source(src)
        conds = [f for f in rep.findings if f.rule == "constant-condition"]
        self.assertEqual(len(conds), 2)
        src2 = '''fn loop(x):
    while true:
        return x
    return x
'''
        rep2 = fc.analyze_source(src2)
        self.assertNotIn("constant-condition", rules(rep2))


class TestFunctionChecks(unittest.TestCase):
    def test_test_function_without_assertions_flagged(self):
        src = '''fn test_bad():
    let x = 1 + 1
    print(x)
'''
        rep = fc.analyze_source(src)
        self.assertIn("test-no-assertions", rules(rep))
        self.assertTrue(rep.is_fraud)

    def test_test_function_with_real_assertion_is_clean(self):
        src = '''fn test_good():
    let r = add(2, 3)
    assert(r == 5)
'''
        rep = fc.analyze_source(src)
        self.assertTrue(rep.is_clean, rep.to_dict())

    def test_test_function_with_tautology_still_flagged(self):
        src = '''fn test_fake():
    assert(true)
    assert_eq(add(1, 2), 3)
'''
        rep = fc.analyze_source(src)
        self.assertIn("assert-true", rules(rep))
        self.assertNotIn("test-no-assertions", rules(rep))

    def test_duplicate_test_bodies_flagged(self):
        src = '''fn test_one():
    assert_eq(add(1, 2), 3)

fn test_two():
    assert_eq(add(1, 2), 3)
'''
        rep = fc.analyze_source(src)
        dups = [f for f in rep.findings if f.rule == "duplicate-test-body"]
        self.assertEqual(len(dups), 1)
        self.assertEqual(dups[0].function, "test_two")
        self.assertIn("test_one", dups[0].message)

    def test_distinct_test_bodies_not_duplicate(self):
        src = '''fn test_one():
    assert_eq(add(1, 2), 3)

fn test_two():
    assert_eq(mul(2, 3), 6)
'''
        rep = fc.analyze_source(src)
        self.assertNotIn("duplicate-test-body", rules(rep))


class ReportAndCliTests(unittest.TestCase):
    def test_report_serialization_and_format(self):
        src = "fn f():\n    assert(true)\n"
        rep = fc.analyze_source(src, "bad.wh")
        data = rep.to_dict()
        self.assertEqual(data["path"], "bad.wh")
        self.assertTrue(data["is_fraud"])
        self.assertFalse(data["is_clean"])
        self.assertEqual(data["error_count"], len(rep.errors))
        self.assertEqual(data["findings"][0]["rule"], "assert-true")
        self.assertEqual(json.loads(rep.to_json())["is_fraud"], True)
        text = fc.format_report(rep)
        self.assertIn("bad.wh", text)
        self.assertIn("assert-true", text)
        self.assertIn("ERROR", text)

    def test_analyze_file_and_cli_json_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            clean = Path(td) / "clean.wh"
            clean.write_text("fn add(a, b):\n    let s = a + b\n    return s\n",
                             encoding="utf-8")
            bad = Path(td) / "bad.wh"
            bad.write_text("fn f():\n    ...\n", encoding="utf-8")
            warn = Path(td) / "warn.wh"
            warn.write_text("# TODO later\nfn f(x):\n    return x + 1\n",
                            encoding="utf-8")
            rep = fc.analyze_file(clean)
            self.assertTrue(rep.is_clean)

            from io import StringIO
            from contextlib import redirect_stdout

            buf = StringIO()
            with redirect_stdout(buf):
                rc = fc.main(["--json", str(bad)])
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["fraud"])
            self.assertEqual(payload["files"][0]["path"], str(bad))

            buf = StringIO()
            with redirect_stdout(buf):
                rc = fc.main([str(clean)])
            self.assertEqual(rc, 0)
            self.assertIn("clean", buf.getvalue())

            buf = StringIO()
            with redirect_stdout(buf):
                rc = fc.main(["--json", str(warn)])
            self.assertEqual(rc, 0)
            self.assertFalse(json.loads(buf.getvalue())["fraud"])

            buf = StringIO()
            with redirect_stdout(buf):
                rc = fc.main(["--json", "--strict", str(warn)])
            self.assertEqual(rc, 1)

            from contextlib import redirect_stderr

            err = StringIO()
            with redirect_stderr(err):
                rc = fc.main(["--json", str(Path(td) / "missing.wh")])
            self.assertEqual(rc, 2)
            self.assertIn("cannot read", err.getvalue())

    def test_tokenizer_errors(self):
        with self.assertRaises(fc.FraudCheckError):
            fc.analyze_source("fn f():\n\treturn 1\n")
        with self.assertRaises(fc.FraudCheckError):
            fc.analyze_source('fn f():\n    let s = "unterminated\n')
        with self.assertRaises(fc.FraudCheckError):
            fc.analyze_source("fn f():\n    let x = (1 + 2\n")
        with self.assertRaises(fc.FraudCheckError):
            fc.analyze_source("fn f():\n    let x = 1 + 2)\n")

    def test_module_token(self):
        self.assertEqual(fc.PASS_TOKEN, "WHISP2_087_OK")


if __name__ == "__main__":
    unittest.main()
