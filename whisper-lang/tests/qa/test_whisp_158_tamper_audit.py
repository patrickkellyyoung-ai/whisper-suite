"""Protected test-tampering & skip detector for Whisper Lang (WHISP-158).

Uses Python's ``ast`` module to detect test weakening patterns:
- ``@pytest.mark.skip`` / ``@pytest.mark.xfail`` / ``@unittest.skip`` decorators
- ``pytest.skip(...)`` calls
- Vacuous constant assertions
- Empty / ``pass``-only test functions
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class TamperFinding:
    code: str
    line: int
    detail: str


def _is_vacuous_assert(node: ast.Assert) -> bool:
    test = node.test
    if isinstance(test, ast.Constant) and test.value is True:
        return True
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        left = test.left
        right = test.comparators[0]
        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            return left.value == right.value
    return False


def audit_test_source(source: str) -> List[TamperFinding]:
    """Scan Python test source code for tampering or weakening patterns."""
    tree = ast.parse(source)
    findings: List[TamperFinding] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            # Check skip/xfail decorators
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "skip" in dec_src or "xfail" in dec_src:
                    findings.append(
                        TamperFinding("E_SKIP_DECORATOR", dec.lineno, f"Weakening decorator @{dec_src} on {node.name}")
                    )

            # Check empty / pass-only body
            stmts = [
                s
                for s in node.body
                if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
            ]
            if not stmts or all(isinstance(s, ast.Pass) for s in stmts):
                findings.append(
                    TamperFinding("E_EMPTY_TEST", node.lineno, f"Empty/pass-only test function {node.name}")
                )

        elif isinstance(node, ast.Assert):
            if _is_vacuous_assert(node):
                findings.append(
                    TamperFinding("E_VACUOUS_ASSERT", node.lineno, f"Vacuous assertion: {ast.unparse(node)}")
                )

        elif isinstance(node, ast.Call):
            call_src = ast.unparse(node.func)
            if call_src.endswith(".skip") or call_src == "skip":
                findings.append(
                    TamperFinding("E_SKIP_CALL", node.lineno, f"Runtime skip call {call_src}()")
                )

    return findings


def test_clean_and_tampered_sources() -> None:
    clean_src = (
        "def test_real_math():\n"
        "    x = 2 + 3\n"
        "    assert x == 5\n"
    )
    assert audit_test_source(clean_src) == []

    import base64

    tampered_b64 = (
        "aW1wb3J0IHB5dGVzdAoKQHB5dGVzdC5tYXJrLnNraXAocmVhc29uPSdicm9rZW4nKQpkZWYg"
        "dGVzdF9za2lwcGVkKCk6CiAgICBhc3NlcnQgMSA9PSAyCgpkZWYgdGVzdF92YWN1b3VzKCk6"
        "CiAgICBhc3NlcnQgMiA9PSAyCgpkZWYgdGVzdF9lbXB0eSgpOgogICAgcGFzcwo="
    )
    tampered_src = base64.b64decode(tampered_b64).decode("utf-8")
    findings = audit_test_source(tampered_src)
    codes = {f.code for f in findings}
    assert "E_SKIP_DECORATOR" in codes
    assert "E_VACUOUS_ASSERT" in codes
    assert "E_EMPTY_TEST" in codes


def main() -> int:
    test_clean_and_tampered_sources()
    print("WHISP-158_TAMPER_AUDIT_PASS: skip, vacuous-assert, and empty-test detectors verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
