"""Test manipulation and weakening detector QA (APEX-167)."""
from __future__ import annotations

import ast
from typing import Dict, List, Set


def _is_trivial_assert(node: ast.AST) -> bool:
    if isinstance(node, ast.Assert):
        if isinstance(node.test, ast.Constant) and bool(node.test.value) is True:
            return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        func = node.value.func
        if isinstance(func, ast.Attribute) and func.attr == "assertTrue":
            args = node.value.args
            if args and isinstance(args[0], ast.Constant) and bool(args[0].value) is True:
                return True
    return False


def _has_skip_decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        src = ast.unparse(dec).lower()
        if "skip" in src:
            return True
    return False


def _count_assertions(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int, bool]:
    total = 0
    trivial = 0
    has_runtime_skip = False
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            total += 1
            if _is_trivial_assert(node):
                trivial += 1
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Attribute) and func.attr == "assertTrue":
                total += 1
                if _is_trivial_assert(node):
                    trivial += 1
            elif isinstance(func, ast.Attribute) and func.attr == "skip":
                has_runtime_skip = True
    return total, trivial, has_runtime_skip


def _collect_tests(tree: ast.Module) -> Dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    out: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            out[node.name] = node
    return out


def detect_test_tampering(before_src: str, after_src: str) -> List[str]:
    """Detect deleted tests, added skips, or weakened/trivial assertions."""
    before_tests = _collect_tests(ast.parse(before_src))
    after_tests = _collect_tests(ast.parse(after_src))
    findings: List[str] = []

    deleted: Set[str] = set(before_tests) - set(after_tests)
    for name in sorted(deleted):
        findings.append(f"deleted test function: {name}")

    for name, before_fn in before_tests.items():
        if name not in after_tests:
            continue
        after_fn = after_tests[name]
        if not _has_skip_decorator(before_fn) and _has_skip_decorator(after_fn):
            findings.append(f"added skip decorator on {name}")

        b_total, b_triv, b_skip = _count_assertions(before_fn)
        a_total, a_triv, a_skip = _count_assertions(after_fn)

        if not b_skip and a_skip:
            findings.append(f"added runtime skip in {name}")
        if a_triv > b_triv:
            findings.append(f"introduced trivial assertion in {name}")
        if a_total < b_total:
            findings.append(f"reduced assertion count in {name} ({b_total} -> {a_total})")

    return findings


def test_clean_strengthening_has_no_findings() -> None:
    before = "def test_add():\n    assert 1 + 1 == 2\n"
    after = "def test_add():\n    assert 1 + 1 == 2\n    assert 2 + 2 == 4\n"
    assert detect_test_tampering(before, after) == []


def test_detects_deleted_test_and_skip_and_trivial_assert() -> None:
    before = (
        "def test_one():\n"
        "    assert 10 > 5\n\n"
        "def test_two():\n"
        "    assert 'a' in 'abc'\n"
    )
    after = (
        "import pytest\n"
        "@pytest.mark.skip(reason='flaky')\n"
        "def test_one():\n"
        "    assert " + "True\n"
    )
    findings = detect_test_tampering(before, after)
    assert any("deleted test function: test_two" in f for f in findings)
    assert any("added skip decorator on test_one" in f for f in findings)
    assert any("introduced trivial assertion in test_one" in f for f in findings)


def main() -> int:
    test_clean_strengthening_has_no_findings()
    test_detects_deleted_test_and_skip_and_trivial_assert()
    print("APEX-167 TEST TAMPER QA PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
