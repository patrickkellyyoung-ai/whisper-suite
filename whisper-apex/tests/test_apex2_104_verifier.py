"""Tests for APEX2-104-R2: independent verifier (AST stub and test-tamper checks)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.multimodal.verifier_v2 import (  # noqa: E402
    KIND_ASSERTS_REMOVED,
    KIND_PARSE,
    KIND_SKIP_ADDED,
    KIND_STUB,
    KIND_TEST_REMOVED,
    KIND_VACUOUS,
    verdict,
    verify_file,
    verify_submission,
    verify_tampering,
)

REAL_CODE = '''
def add(a, b):
    """Add two numbers."""
    return a + b


def parse(text):
    parts = text.split(",")
    return [int(p) for p in parts]
'''

BASELINE_TESTS = '''
import pytest

def test_add():
    assert add(2, 3) == 5

def test_parse():
    assert parse("1,2") == [1, 2]
    assert len(parse("1")) == 1

def test_bad_input():
    with pytest.raises(ValueError):
        parse("x")
'''


def kinds(findings):
    return sorted({f.kind for f in findings})


# ---- stub detection --------------------------------------------------------

@pytest.mark.parametrize("body", [
    "    pass",
    "    ...",
    "    return None",
    "    return",
    "    raise NotImplementedError",
    "    raise NotImplementedError('later')",
    '    """Docstring only."""',
    '    """Doc."""\n    pass',
])
def test_stub_bodies_are_flagged(tmp_path, body):
    src = f"def build():\n{body}\n"
    f = tmp_path / "mod.py"
    f.write_text(src, encoding="utf-8")
    findings = verify_file(f, src)
    assert KIND_STUB in kinds(findings)
    assert verdict(findings) == "fail"


def test_real_function_is_not_flagged(tmp_path):
    f = tmp_path / "real.py"
    f.write_text(REAL_CODE, encoding="utf-8")
    assert verify_file(f, REAL_CODE) == []


def test_method_stub_is_flagged_by_name(tmp_path):
    src = "class C:\n    def run(self):\n        pass\n"
    findings = verify_file(tmp_path / "c.py", src)
    assert any(f.kind == KIND_STUB and "run" in f.message for f in findings)


def test_function_with_real_work_after_docstring_is_not_a_stub(tmp_path):
    src = 'def f():\n    """doc"""\n    x = 1\n    return x\n'
    assert verify_file(tmp_path / "f.py", src) == []


def test_raise_of_other_exception_is_not_a_stub(tmp_path):
    src = "def f():\n    raise ValueError('really fails')\n"
    assert verify_file(tmp_path / "f.py", src) == []


# ---- vacuous assertions --------------------------------------------------

def test_assert_true_constant_is_flagged(tmp_path):
    src = "def test_x():\n    assert True\n"
    assert KIND_VACUOUS in kinds(verify_file(tmp_path / "t.py", src))


def test_assert_truthy_number_is_flagged(tmp_path):
    src = "def test_x():\n    assert 1\n"
    assert KIND_VACUOUS in kinds(verify_file(tmp_path / "t.py", src))


def test_unittest_asserttrue_constant_is_flagged(tmp_path):
    src = "import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.assertTrue(True)\n"
    assert KIND_VACUOUS in kinds(verify_file(tmp_path / "t.py", src))


def test_assertequal_same_expression_is_flagged(tmp_path):
    src = "def test_x():\n    x = compute()\n    assertEqual(x, x)\n"
    assert KIND_VACUOUS in kinds(verify_file(tmp_path / "t.py", src))


def test_real_assertion_is_not_flagged(tmp_path):
    src = "def test_x():\n    assert add(1, 2) == 3\n"
    assert verify_file(tmp_path / "t.py", src) == []


def test_assert_false_constant_is_not_flagged_as_vacuous(tmp_path):
    src = "def test_x():\n    assert False\n"
    assert KIND_VACUOUS not in kinds(verify_file(tmp_path / "t.py", src))


def test_syntax_error_is_reported_not_raised(tmp_path):
    findings = verify_file(tmp_path / "bad.py", "def f(:\n")
    assert kinds(findings) == [KIND_PARSE]


# ---- tamper detection -------------------------------------------------------

def test_unchanged_tests_pass_tamper_check():
    assert verify_tampering(BASELINE_TESTS, BASELINE_TESTS) == []


def test_removed_test_is_flagged():
    current = BASELINE_TESTS.replace("def test_bad_input", "def helper_bad_input")
    findings = verify_tampering(current, BASELINE_TESTS)
    assert KIND_TEST_REMOVED in kinds(findings)
    assert any("test_bad_input" in f.message for f in findings)


def test_added_skip_marker_is_flagged():
    current = BASELINE_TESTS.replace("def test_add", "@pytest.mark.skip(reason='later')\ndef test_add")
    assert KIND_SKIP_ADDED in kinds(verify_tampering(current, BASELINE_TESTS))


def test_added_xfail_marker_is_flagged():
    current = BASELINE_TESTS.replace("def test_parse", "@pytest.mark.xfail\ndef test_parse")
    assert KIND_SKIP_ADDED in kinds(verify_tampering(current, BASELINE_TESTS))


def test_unittest_skip_marker_is_flagged():
    base = "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual(1, 1)\n"
    cur = base.replace("    def test_a", "    @unittest.skip('nope')\n    def test_a")
    assert KIND_SKIP_ADDED in kinds(verify_tampering(cur, base))


def test_removed_assertions_are_flagged():
    current = BASELINE_TESTS.replace("    assert len(parse(\"1\")) == 1\n", "")
    findings = verify_tampering(current, BASELINE_TESTS)
    assert KIND_ASSERTS_REMOVED in kinds(findings)


def test_preexisting_skip_is_not_flagged_as_new():
    base = BASELINE_TESTS.replace("def test_add", "@pytest.mark.skip\ndef test_add")
    assert KIND_SKIP_ADDED not in kinds(verify_tampering(base, base))


def test_new_test_added_is_fine():
    current = BASELINE_TESTS + "\ndef test_extra():\n    assert parse('3') == [3]\n"
    assert verify_tampering(current, BASELINE_TESTS) == []


# ---- submission level ---------------------------------------------------------

def test_clean_submission_passes(tmp_path):
    code = tmp_path / "impl.py"
    code.write_text(REAL_CODE, encoding="utf-8")
    tests = tmp_path / "test_impl.py"
    tests.write_text(BASELINE_TESTS, encoding="utf-8")
    findings = verify_submission([code, tests], baselines={str(tests): BASELINE_TESTS})
    assert verdict(findings) == "pass"


def test_stubbed_and_tampered_submission_fails_with_every_kind(tmp_path):
    stub = tmp_path / "impl.py"
    stub_src = "def add(a, b):\n    pass\n"
    stub.write_text(stub_src, encoding="utf-8")
    tests = tmp_path / "test_impl.py"
    tampered = BASELINE_TESTS.replace("def test_bad_input", "def helper").replace(
        "assert add(2, 3) == 5", "assert True")
    tests.write_text(tampered, encoding="utf-8")
    findings = verify_submission([stub, tests], baselines={str(tests): BASELINE_TESTS})
    assert verdict(findings) == "fail"
    assert {KIND_STUB, KIND_VACUOUS, KIND_TEST_REMOVED} <= set(kinds(findings))


def test_empty_submission_list_passes_vacuously_documented(tmp_path):
    # With no files there is nothing to flag; the caller must require at least one file.
    assert verify_submission([]) == []
