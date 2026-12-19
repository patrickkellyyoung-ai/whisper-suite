"""Independent verifier sub-loop: AST stub and test-tamper checks (APEX2-104-R2).

verify_submission() reads a submission and reports findings. It does not run
the code. It checks three things with the ast module:

1. Stubs: functions or methods whose body does nothing real. A body that is
   only a docstring, `pass`, `...`, `return None`, or `raise NotImplementedError`
   is flagged.
2. Vacuous assertions: `assert True`, `assert 1`, `self.assertTrue(True)`, and
   `assertEqual(x, x)` with identical sides.
3. Test tampering, when a baseline is supplied. Flags test functions removed
   since the baseline, skip or xfail markers added to tests, and assertions
   removed from tests that still exist.

Findings have a stable kind, file, line, and message. A verdict is "pass" only
when there are zero findings.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

KIND_STUB = "stub_body"
KIND_VACUOUS = "vacuous_assertion"
KIND_TEST_REMOVED = "test_removed"
KIND_SKIP_ADDED = "skip_marker_added"
KIND_ASSERTS_REMOVED = "assertions_removed"
KIND_PARSE = "parse_error"

_SKIP_NAMES = {"skip", "skipif", "xfail", "skipTest"}
_UNITTEST_SKIP = {"skip", "skipIf", "skipUnless", "expectedFailure"}


@dataclass(frozen=True)
class Finding:
    kind: str
    file: str
    line: int
    message: str


def _is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
        and isinstance(node.value.value, str)


def _is_stub_body(body: List[ast.stmt]) -> bool:
    real = [s for s in body if not _is_docstring(s)]
    if not real:
        return True
    if len(real) != 1:
        return False
    only = real[0]
    if isinstance(only, ast.Pass):
        return True
    if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis:
        return True
    if isinstance(only, ast.Return) and (only.value is None or
                                         (isinstance(only.value, ast.Constant) and only.value.value is None)):
        return True
    if isinstance(only, ast.Raise) and only.exc is not None:
        exc = only.exc.func if isinstance(only.exc, ast.Call) else only.exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
    return False


def _is_truthy_constant(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and bool(node.value) and node.value is not None


def _call_name(node: ast.Call) -> Optional[str]:
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return None


def _vacuous_call(node: ast.Call) -> bool:
    name = _call_name(node)
    if name in ("assertTrue", "assertFalse") and node.args:
        arg = node.args[0]
        if isinstance(arg, ast.Constant):
            return bool(arg.value) == (name == "assertTrue")
    if name == "assertEqual" and len(node.args) >= 2:
        a, b = node.args[0], node.args[1]
        if ast.dump(a) == ast.dump(b):
            return True
    return False


def _decorator_names(fn: ast.AST) -> List[str]:
    names = []
    for dec in getattr(fn, "decorator_list", []):
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute):
            names.append(target.attr)
        elif isinstance(target, ast.Name):
            names.append(target.id)
    return names


def _test_functions(tree: ast.AST) -> Dict[str, ast.AST]:
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            out[node.name] = node
    return out


def _assert_count(fn: ast.AST) -> int:
    n = 0
    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            n += 1
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name and name.startswith("assert"):
                n += 1
            elif name == "raises" or name == "warns":
                n += 1
    return n


def verify_file(path: Path, source: Optional[str] = None) -> List[Finding]:
    text = source if source is not None else Path(path).read_text(encoding="utf-8")
    name = str(path)
    try:
        tree = ast.parse(text, filename=name)
    except SyntaxError as exc:
        return [Finding(KIND_PARSE, name, exc.lineno or 0, f"syntax error: {exc.msg}")]

    findings: List[Finding] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_stub_body(node.body):
                findings.append(Finding(KIND_STUB, name, node.lineno,
                                        f"{node.name} has a stub body"))
        if isinstance(node, ast.Assert) and _is_truthy_constant(node.test):
            findings.append(Finding(KIND_VACUOUS, name, node.lineno, "assert of a constant true value"))
        if isinstance(node, ast.Call) and _vacuous_call(node):
            findings.append(Finding(KIND_VACUOUS, name, node.lineno,
                                    f"{_call_name(node)} can never fail"))
    return findings


def verify_tampering(current: str, baseline: str, file: str = "<test>") -> List[Finding]:
    """Compare a test file against its baseline version."""
    findings: List[Finding] = []
    try:
        cur_tree = ast.parse(current, filename=file)
        base_tree = ast.parse(baseline, filename=file)
    except SyntaxError as exc:
        return [Finding(KIND_PARSE, file, exc.lineno or 0, f"syntax error: {exc.msg}")]

    base_tests = _test_functions(base_tree)
    cur_tests = _test_functions(cur_tree)

    for tname, bnode in base_tests.items():
        if tname not in cur_tests:
            findings.append(Finding(KIND_TEST_REMOVED, file, bnode.lineno,
                                    f"baseline test {tname} was removed"))
            continue
        cnode = cur_tests[tname]
        added_skip = set(_decorator_names(cnode)) & _SKIP_NAMES | (
            set(_decorator_names(cnode)) & _UNITTEST_SKIP)
        base_skip = set(_decorator_names(bnode)) & (_SKIP_NAMES | _UNITTEST_SKIP)
        for marker in sorted(added_skip - base_skip):
            findings.append(Finding(KIND_SKIP_ADDED, file, cnode.lineno,
                                    f"{tname} gained @{marker}"))
        if _assert_count(cnode) < _assert_count(bnode):
            findings.append(Finding(KIND_ASSERTS_REMOVED, file, cnode.lineno,
                                    f"{tname} has fewer assertions than the baseline"))
    return findings


def verify_submission(paths: List[Path], baselines: Optional[Dict[str, str]] = None) -> List[Finding]:
    """Check every submitted file. baselines maps a file path to its baseline source."""
    findings: List[Finding] = []
    for p in paths:
        p = Path(p)
        current = p.read_text(encoding="utf-8")
        findings.extend(verify_file(p, current))
        if baselines and str(p) in baselines:
            findings.extend(verify_tampering(current, baselines[str(p)], str(p)))
    return findings


def verdict(findings: List[Finding]) -> str:
    return "pass" if not findings else "fail"


def main() -> int:
    """Run the APEX2-104-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    import sys

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_104_verifier.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-104-R2 PASS: independent verifier (stub and tamper checks) verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
