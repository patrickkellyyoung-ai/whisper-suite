# APEX-166: AST stub & fake-handler detector QA.
#
# The detector implemented here audits Python sources for the shapes
# of unfinished or faked work:
#   * pass-only / ellipsis-only function bodies (excluding abstract
#     methods in ABC/Protocol classes, which are legitimate);
#   * `raise NotImplementedError` bodies;
#   * fake handlers: functions whose names claim handling/processing
#     (handle_*, process_*, *_handler, on_*) yet return a constant
#     without doing any work.
#
# Suites: exact findings (file/line/function/kind) on synthetic
# modules, abstract-class allowances, and a zero-finding scan of this
# repository's production tree (apex/).
#
# Run: python tests/qa/test_apex_166_stub_detect.py
from __future__ import annotations

import ast
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HANDLER_PREFIXES = ("handle_", "process_", "on_")

# Framework override hooks whose intentional no-op body is an idiom,
# not a stub (e.g. silencing BaseHTTPRequestHandler.log_message in
# smoke-test handlers). Narrow by exact method name.
NOOP_HOOK_ALLOWLIST = frozenset({"log_message"})


@dataclass
class StubFinding:
    path: str
    line: int
    function: str
    kind: str  # pass-only | ellipsis-only | notimplemented | fake-handler
    severity: str  # stub | suspect

    def to_dict(self) -> dict:
        return {"path": self.path, "line": self.line, "function": self.function,
                "kind": self.kind, "severity": self.severity}


def _body_without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def _is_constant_expr(node: ast.expr | None) -> bool:
    if node is None:
        return True  # bare `return`
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Dict):
        return all(_is_constant_expr(k) and _is_constant_expr(v)
                   for k, v in zip(node.keys, node.values))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_constant_expr(e) for e in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_constant_expr(node.operand)
    return False


def _is_constant_return(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Return) and _is_constant_expr(stmt.value)


def _is_fake_handler_name(name: str) -> bool:
    return name.startswith(HANDLER_PREFIXES) or name.endswith("_handler")


def detect_stubs_in_source(text: str, path: str = "<string>") -> list[StubFinding]:
    """All stub/fake-handler findings in one Python source text."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    findings: list[StubFinding] = []

    def check_function(node, qualname: str, in_abstract_class: bool) -> None:
        body = _body_without_docstring(node.body)
        if not body:
            return
        if all(isinstance(s, ast.Pass) for s in body):
            if not in_abstract_class and not (
                    node.name in NOOP_HOOK_ALLOWLIST and "." in qualname):
                findings.append(StubFinding(path, node.lineno, qualname, "pass-only", "stub"))
            return
        if all(isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
               and s.value.value is Ellipsis for s in body):
            if not in_abstract_class:
                findings.append(StubFinding(path, node.lineno, qualname, "ellipsis-only", "stub"))
            return
        if len(body) == 1 and isinstance(body[0], ast.Raise) and body[0].exc is not None:
            exc = body[0].exc
            exc_name = exc.func.id if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) \
                else getattr(exc, "id", "")
            if exc_name == "NotImplementedError" and not in_abstract_class:
                findings.append(StubFinding(path, node.lineno, qualname, "notimplemented", "stub"))
            return
        # Fake handler: handler-named, single constant return, no work.
        if _is_fake_handler_name(node.name) and len(body) == 1 and _is_constant_return(body[0]):
            findings.append(StubFinding(path, node.lineno, qualname, "fake-handler", "suspect"))

    def visit(node: ast.AST, prefix: str, in_abstract: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                bases = {ast.unparse(b) for b in child.decorator_list}
                base_names = {ast.unparse(b) for b in child.bases}
                abstract = bool(bases & {"abstractmethod"}) or bool(
                    base_names & {"ABC", "Protocol", "abc.ABC", "typing.Protocol"})
                visit(child, prefix + child.name + ".", abstract)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decorators = {ast.unparse(d) for d in child.decorator_list}
                check_function(child, prefix + child.name,
                               in_abstract or "abstractmethod" in decorators)
                visit(child, prefix + child.name + ".", False)
            else:
                visit(child, prefix, in_abstract)

    visit(tree, "", False)
    findings.sort(key=lambda f: (f.line, f.function))
    return findings


def scan_tree(root: Path) -> list[StubFinding]:
    findings: list[StubFinding] = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        findings.extend(detect_stubs_in_source(
            path.read_text(encoding="utf-8", errors="ignore"),
            path.relative_to(root).as_posix()))
    return findings


# --------------------------------------------------------------------------
SYNTHETIC = '''
from abc import ABC, abstractmethod


def pass_only():
    pass


def ellipsis_only():
    ...


def not_impl():
    raise NotImplementedError("later")


def handle_request(req):
    return {"ok": True}


def real_compute(x):
    return x * 2 + 1


class Base(ABC):
    @abstractmethod
    def required(self):
        ...

    def concrete(self):
        return 42


class Plain:
    def empty_method(self):
        pass
'''


def kinds(findings):
    return {(f.function, f.kind, f.severity) for f in findings}


def test_exact_findings_on_synthetic_module():
    findings = detect_stubs_in_source(SYNTHETIC, "mod.py")
    found = kinds(findings)
    assert ("pass_only", "pass-only", "stub") in found
    assert ("ellipsis_only", "ellipsis-only", "stub") in found
    assert ("not_impl", "notimplemented", "stub") in found
    assert ("handle_request", "fake-handler", "suspect") in found
    assert ("Plain.empty_method", "pass-only", "stub") in found
    # Legitimate code is NOT flagged:
    names = {f.function for f in findings}
    assert "real_compute" not in names
    assert "Base.concrete" not in names
    assert "Base.required" not in names  # abstract method allowance

    by_func = {f.function: f for f in findings}
    assert by_func["pass_only"].line == 5, by_func["pass_only"].to_dict()
    assert by_func["handle_request"].line == 17, by_func["handle_request"].to_dict()
    assert all(f.path == "mod.py" for f in findings)


def test_handler_rules_are_name_scoped():
    src = '''
def compute_total(items):
    return True


def on_click(event):
    return None


defGood = None


def handle_ok(x):
    y = x + 1
    return y
'''
    findings = detect_stubs_in_source(src)
    found = kinds(findings)
    # Constant-returning non-handler helpers are not fake handlers.
    assert not any(f == "compute_total" for f, _, _ in found)
    assert ("on_click", "fake-handler", "suspect") in found
    assert not any(f == "handle_ok" for f, _, _ in found)  # does real work


def test_scan_tree_on_temp_repo():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        (root / "good.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
        (root / "bad.py").write_text("def g():\n    pass\n", encoding="utf-8")
        findings = scan_tree(root)
        assert len(findings) == 1 and findings[0].path == "bad.py"
        assert findings[0].function == "g" and findings[0].kind == "pass-only"


def test_real_production_tree_has_zero_stubs():
    findings = scan_tree(ROOT / "apex")
    stubs = [f for f in findings if f.severity == "stub"]
    assert stubs == [], [s.to_dict() for s in stubs[:10]]
    # Suspects (fake-handler shaped) are reported for audit visibility;
    # the production tree must not hide any either.
    suspects = [f for f in findings if f.kind == "fake-handler"]
    assert suspects == [], [s.to_dict() for s in suspects[:10]]
    print(f"  production scan clean: {len(findings)} findings over apex/")


test_exact_findings_on_synthetic_module()
test_handler_rules_are_name_scoped()
test_scan_tree_on_temp_repo()
test_real_production_tree_has_zero_stubs()

print("APEX-166 PASS: AST detector finds pass/ellipsis/NotImplemented stubs + fake handlers exactly; production tree zero stubs")
print("APEX166_STUB_DETECT_OK")
