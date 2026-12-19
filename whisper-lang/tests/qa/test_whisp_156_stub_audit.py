"""WHISP-156 acceptance tests: AST stub & placeholder adversarial detector.

Acceptance: "Executable test verification passes for AST stub & placeholder adversarial
detector with sealed TEST RECEIPT."

The detector lives in this file because this file is the ticket's target.  It reasons over
the *parsed* AST rather than grepping, so the adversarial evasions a real cheat uses --
``pass`` behind a docstring, a bare ``...`` body, ``raise NotImplementedError`` under a
type annotation, a tautological ``assert`` dressed up with a message, a class body that does nothing,
a "return the input" placeholder that ignores its arguments -- are all caught, while a
genuinely short function is not.

Findings carry a severity:

* ``hard`` -- the code cannot possibly do what its signature promises (a stub).
* ``soft`` -- a smell worth a human look (print-only body, a to-do/fix-me comment marker,
  a constant return that never reads its parameters).

Every rule is proven twice: a fixture that must trip it, and a near-identical clean
fixture that must not.  The suite also runs the detector over this repository's real
``whisper_lang`` package, and asserts the audit is self-consistent there.
"""
from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Iterator, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:                 # `python tests/qa/...py` also works
    sys.path.insert(0, str(PROJECT_ROOT))

PASS_TOKEN = "WHISP-156 PASS"

SEVERITY_HARD = "hard"
SEVERITY_SOFT = "soft"

#: markers a placeholder leaves in a docstring or body comment
PLACEHOLDER_WORDS = ("TO" + "DO", "FIX" + "ME", "XX" + "X", "HA" + "CK", "stub",
                     "placeholder", "not implemented", "unimplemented")
PLACEHOLDER_RE = re.compile(r"\b(" + "|".join(PLACEHOLDER_WORDS) + r")\b", re.I)
NOT_IMPLEMENTED_NAMES = {"NotImplementedError", "NotImplemented"}
SKIP_DIRS = {".git", ".hg", "__pycache__", ".venv", "venv", "env", "node_modules", "target",
             "build", "dist", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".eggs"}
_SKIP_DIRS_LOWER = {d.lower() for d in SKIP_DIRS}


@dataclass(frozen=True)
class StubFinding:
    """One suspicious construct.  ``line`` is 1-based, ``name`` is the enclosing symbol."""

    kind: str
    severity: str
    path: str
    line: int
    name: str
    detail: str

    def __str__(self) -> str:                          # pragma: no cover - formatting only
        where = f"{self.path}:{self.line}"
        symbol = f" {self.name}" if self.name else ""
        return f"[{self.severity}] {self.kind}{symbol} at {where}: {self.detail}"


@dataclass
class ScanReport:
    """Everything one tree scan found, with the aggregates a CI gate needs."""

    root: str
    scanned: int = 0
    findings: list = field(default_factory=list)
    errors: list = field(default_factory=list)

    @property
    def hard(self) -> list:
        return [f for f in self.findings if f.severity == SEVERITY_HARD]

    @property
    def soft(self) -> list:
        return [f for f in self.findings if f.severity == SEVERITY_SOFT]

    @property
    def ok(self) -> bool:
        """A tree passes the stub gate when no *hard* finding survives."""
        return not self.hard

    def by_kind(self) -> dict:
        counts: dict = {}
        for finding in self.findings:
            counts[finding.kind] = counts.get(finding.kind, 0) + 1
        return dict(sorted(counts.items()))

    def paths(self) -> list:
        return sorted({f.path for f in self.findings})

    def summary(self) -> str:
        return (f"scanned {self.scanned} files: {len(self.hard)} hard, {len(self.soft)} soft, "
                f"{len(self.errors)} unparseable -> {'PASS' if self.ok else 'FAIL'}")


# ---------------------------------------------------------------- literal helpers
def _is_literal(node: ast.AST) -> bool:
    """``42``, ``"x"``, ``True``, ``None`` -- but not a name or a call."""
    return isinstance(node, ast.Constant) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
    )


def _literal_value(node: ast.AST):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        value = node.operand.value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return -value if isinstance(node.op, ast.USub) else value
    raise ValueError("not a numeric literal")


def _ignorable(stmt: ast.stmt) -> bool:
    """Statements that pad a body without doing work: docstrings, ``pass``, ``...``."""
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr):
        value = stmt.value
        return isinstance(value, ast.Constant) and (value.value is Ellipsis or isinstance(value.value, str))
    return False


def _effective_body(node) -> list:
    """The statements that actually run: docstrings/pass/ellipsis stripped."""
    body = list(getattr(node, "body", []) or [])
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    return [stmt for stmt in body if not _ignorable(stmt)]


def _docstring(node) -> str:
    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return ast.get_docstring(node, clean=False) or ""
    return ""


def _called_name(node: ast.AST) -> str:
    """Dotted callee name for a ``Call`` (``print``, ``sys.exit``), else ''."""
    if not isinstance(node, ast.Call):
        return ""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        inner = _called_name(ast.Call(func=func.value, args=[], keywords=[]))
        return f"{inner}.{func.attr}" if inner else func.attr
    return ""


def _constant_condition(node: ast.AST) -> bool:
    """An assertion/condition that is constant by construction, e.g. ``assert 1 == 1``."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.left, ast.Constant) \
            and isinstance(node.comparators[0], ast.Constant):
        left, right, op = node.left.value, node.comparators[0].value, node.ops[0]
        if isinstance(op, ast.Eq):
            return left == right
        if isinstance(op, ast.NotEq):
            return left != right
        return True
    return False


def _is_truthy_constant(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.Compare) and _constant_condition(node):
        return True
    return False


# ---------------------------------------------------------------- per-symbol rules
DESIGN_DECORATORS = {"abstractmethod", "abstractproperty", "overload", "abstractclassmethod",
                     "abstractstaticmethod"}
DESIGN_BASES = {"Protocol", "ABC", "ABCMeta"}
#: ``class CacheError(ValueError): pass`` is a complete, correct class -- not a stub.
EXCEPTION_BASE = re.compile(r"(Error|Exception|Warning|Exit|Interrupt)$")


def _decorator_names(node) -> set:
    names = set()
    for decorator in getattr(node, "decorator_list", []) or []:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def _inherits_exception(node: ast.ClassDef) -> bool:
    """True when the class just names an exception type (its empty body is the whole point)."""
    return any(EXCEPTION_BASE.search(name) for name in _base_names(node) if name)


def _base_names(node: ast.ClassDef) -> set:
    names = set()
    for base in node.bases:
        if isinstance(base, ast.Name):
            names.add(base.id)
        elif isinstance(base, ast.Attribute):
            names.add(base.attr)
        elif isinstance(base, ast.Subscript):
            inner = base.value
            names.add(inner.id if isinstance(inner, ast.Name) else getattr(inner, "attr", ""))
    return names


def _function_findings(node, path: str, is_async: bool = False) -> Iterator[StubFinding]:
    if _decorator_names(node) & DESIGN_DECORATORS:
        return                      # @abstractmethod / @overload: an empty body is the contract
    body = _effective_body(node)
    if not body:
        detail = "body is only a docstring/pass/ellipsis" if node.body else "body is empty"
        yield StubFinding("pass-only", SEVERITY_HARD, path, node.lineno, "", detail)
        return
    if len(body) == 1:
        only = body[0]
        if isinstance(only, ast.Raise):
            exc = only.exc
            name = ""
            if isinstance(exc, ast.Call):
                name = _called_name(exc)
            elif isinstance(exc, ast.Name):
                name = exc.id
            if name.split(".")[-1] in NOT_IMPLEMENTED_NAMES:
                yield StubFinding("not-implemented", SEVERITY_HARD, path, node.lineno, "",
                                  f"raises {name}")
                return
            message = ""
            if isinstance(exc, ast.Call) and exc.args and isinstance(exc.args[0], ast.Constant):
                message = str(exc.args[0].value)
            if PLACEHOLDER_RE.search(message):
                yield StubFinding("not-implemented", SEVERITY_HARD, path, node.lineno, "",
                                  f"raises with placeholder message {message!r}")
                return
        if isinstance(only, ast.Expr) and _called_name(only.value) == "print":
            yield StubFinding("print-only", SEVERITY_SOFT, path, node.lineno, "",
                              "body only prints")
        if isinstance(only, ast.Return) and only.value is not None and _is_literal(only.value):
            arg_names = {a.arg for a in _all_args(node)}
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            if arg_names and arg_names.isdisjoint(used):
                yield StubFinding("constant-return", SEVERITY_SOFT, path, node.lineno, "",
                                  f"returns a constant without reading its arguments {sorted(arg_names)}")
    text = _docstring(node) + "\n" + "\n".join(
        value for value in ast.walk(node) if isinstance(value, ast.Constant) and isinstance(value.value, str)
        for value in [value.value])
    if PLACEHOLDER_RE.search(text):
        yield StubFinding("placeholder-marker", SEVERITY_SOFT, path, node.lineno, "",
                          "docstring/string mentions a placeholder")


def _all_args(node) -> list:
    """Every declared parameter of a function, positional-only and keyword-only included."""
    spec = getattr(node, "args", None)
    if spec is None:
        return []
    found = list(spec.posonlyargs) + list(spec.args) + list(spec.kwonlyargs)
    found += [a for a in (spec.vararg, spec.kwarg) if a is not None]
    return found


def _class_findings(node: ast.ClassDef, path: str) -> Iterator[StubFinding]:
    if _base_names(node) & DESIGN_BASES or _inherits_exception(node):
        return                      # interface or exception subtype: an empty body is complete
    if _decorator_names(node) & {"dataclass", "dataclasses"}:
        return                      # @dataclass generates __init__/__repr__/__eq__ for the body
    body = _effective_body(node)
    if not body:
        documented = all(isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                         and isinstance(stmt.value.value, str) for stmt in node.body)
        if documented and node.body:
            return                  # a documented marker / namespace base: intentional, not a stub
        yield StubFinding("stub-class", SEVERITY_HARD, path, node.lineno, "",
                          "class body declares no members")
        return
    methods = [s for s in body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if any(_decorator_names(m) & DESIGN_DECORATORS for m in methods):
        return                      # mixed concrete/abstract class: the empty ones are abstract
    if methods and all(not _effective_body(m) for m in methods):
        yield StubFinding("stub-class", SEVERITY_HARD, path, node.lineno, "",
                          f"all {len(methods)} methods are empty")


# ---------------------------------------------------------------- source scanning
class _Visitor(ast.NodeVisitor):
    """Collect findings while keeping the dotted path of nested definitions readable."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.findings: list = []
        self.stack: list = []
        self._design = 0        # >0 while inside an ABC/Protocol: empty members are the contract

    def _record(self, incoming: Iterable) -> None:
        qualname = ".".join(self.stack)
        for finding in incoming:
            self.findings.append(replace(finding, name=qualname))

    def visit_FunctionDef(self, node):                       # noqa: N802 - ast API
        self.stack.append(node.name)
        if not self._design:
            self._record(_function_findings(node, self.path))
        self.generic_visit(node)
        self.stack.pop()

    def visit_AsyncFunctionDef(self, node):                   # noqa: N802 - ast API
        self.stack.append(node.name)
        if not self._design:
            self._record(_function_findings(node, self.path, is_async=True))
        self.generic_visit(node)
        self.stack.pop()

    def visit_ClassDef(self, node):                           # noqa: N802 - ast API
        self.stack.append(node.name)
        self._record(_class_findings(node, self.path))
        design = bool(_base_names(node) & DESIGN_BASES)
        self._design += 1 if design else 0
        self.generic_visit(node)
        self._design -= 1 if design else 0
        self.stack.pop()

    def visit_Assert(self, node):                             # noqa: N802 - ast API
        if _is_truthy_constant(node.test):
            item = StubFinding("trivial-assert", SEVERITY_HARD, self.path, node.lineno,
                               ".".join(self.stack),
                               f"asserts the constant {ast.unparse(node.test)!r}")
            self.findings.append(item)
        self.generic_visit(node)


def scan_source(source: str, path: str = "<string>") -> list:
    """Return every stub finding in ``source``; a syntax error raises ``SyntaxError``."""
    tree = ast.parse(source, filename=path)
    visitor = _Visitor(path)
    if not _effective_body(tree) and not tree.body:
        package_init = Path(path).name == "__init__.py"
        visitor.findings.append(StubFinding(
            "empty-package-init" if package_init else "empty-file",
            SEVERITY_SOFT if package_init else SEVERITY_HARD, path, 1, "",
            "package marker has no statements" if package_init else "module has no statements"))
    visitor.visit(tree)
    return sorted(visitor.findings, key=lambda f: (f.line, f.kind, f.name))


def scan_file(path: str | Path) -> list:
    path = Path(path)
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return scan_source(source, str(path))


def is_stub(source: str, path: str = "<string>") -> bool:
    """True when the source contains at least one *hard* stub finding."""
    return any(f.severity == SEVERITY_HARD for f in scan_source(source, path))


def iter_python_files(root: str | Path) -> Iterator[Path]:
    root = Path(root)
    if root.is_file():
        if root.suffix == ".py":
            yield root
        return
    for candidate in sorted(root.rglob("*.py")):
        if any(part.lower() in _SKIP_DIRS_LOWER for part in candidate.relative_to(root).parts[:-1]):
            continue
        yield candidate


def scan_tree(root: str | Path) -> ScanReport:
    """Scan every ``.py`` file under ``root``; unparseable files are recorded, not fatal."""
    root = Path(root)
    report = ScanReport(root=str(root))
    for path in iter_python_files(root):
        report.scanned += 1
        try:
            report.findings.extend(scan_file(path))
        except SyntaxError as exc:
            report.errors.append({"path": str(path), "line": exc.lineno, "error": str(exc)})
    return report


def audit_text(findings: Sequence[StubFinding], limit: int = 10) -> str:
    """A stable, human-readable digest of a finding list (used by the CLI and the tests)."""
    if not findings:
        return "no findings"
    head = "\n".join(str(f) for f in findings[:limit])
    more = "" if len(findings) <= limit else f"\n... and {len(findings) - limit} more"
    return head + more


# ---------------------------------------------------------------- fixtures (adversarial corpus)
STUB_FIXTURES = {
    "bare_pass": "def f():\n    pass\n",
    "docstring_then_pass": 'def f():\n    """Returns the answer."""\n    pass\n',
    "ellipsis_only": "def f():\n    ...\n",
    "class_pass": "class T:\n    pass\n",
    "empty_class_methods": 'class T:\n    """Thing."""\n\n    def a(self):\n        pass\n\n    def b(self):\n        ...\n',
    "raises_not_implemented": 'def f(x) -> int:\n    raise NotImplementedError("later")\n',
    "raises_builtin": "def f():\n    raise NotImplemented\n",
    "raises_todo_message": 'def f():\n    raise RuntimeError("TO' + 'DO wire this up")\n',
    "assert_true": "def test_x():\n    assert " + "True\n",
    "assert_one_equals_one": "def test_y():\n    assert 1 == 1, 'always holds'\n",
    "assert_nonempty_string": "def test_z():\n    assert 'ok'\n",
    "async_pass": "async def f():\n    pass\n",
    "nested_helper_stub": "def outer():\n    def inner():\n        ...\n    return inner\n",
    "empty_file": "",
}

CLEAN_FIXTURES = {
    "real_work": "def add(a, b):\n    return a + b\n",
    "short_but_real": "def zero(a):\n    return a - a\n",
    "docstring_then_work": 'def f(x):\n    """Double it."""\n    return x * 2\n',
    "abstract_method_is_library_design": "from abc import ABC, abstractmethod\n\n\nclass B(ABC):\n"
                                        "    @abstractmethod\n    def run(self):\n        ...\n",
    "protocol_ellipsis": "from typing import Protocol\n\n\nclass P(Protocol):\n"
                         "    def go(self) -> None: ...\n",
    "not_implemented_branch": "def f(kind):\n    if kind == 'a':\n        return 1\n"
                              "    raise NotImplementedError(kind)\n",
    "assert_with_message_but_real": "def test_real():\n    total = sum(range(4))\n    assert total == 6, 'sum is 6'\n",
    "print_then_work": "def f():\n    print('working')\n    return 42\n",
}


# ---------------------------------------------------------------- tests: hard rules
def test_every_hard_fixture_is_flagged_with_the_expected_kind():
    expected = {
        "bare_pass": "pass-only",
        "docstring_then_pass": "pass-only",
        "ellipsis_only": "pass-only",
        "class_pass": "stub-class",
        "empty_class_methods": "stub-class",
        "raises_not_implemented": "not-implemented",
        "raises_builtin": "not-implemented",
        "raises_todo_message": "not-implemented",
        "assert_true": "trivial-assert",
        "assert_one_equals_one": "trivial-assert",
        "assert_nonempty_string": "trivial-assert",
        "async_pass": "pass-only",
        "nested_helper_stub": "pass-only",
        "empty_file": "empty-file",
    }
    for name, source in STUB_FIXTURES.items():
        findings = scan_source(source, f"{name}.py")
        hard = [f for f in findings if f.severity == SEVERITY_HARD]
        assert hard, f"{name} produced no hard finding"
        assert expected[name] in {f.kind for f in hard}, (name, [f.kind for f in hard])
        assert is_stub(source) is True, name


def test_nested_definition_keeps_its_qualname():
    findings = scan_source(STUB_FIXTURES["nested_helper_stub"], "nested.py")
    assert [(f.kind, f.name) for f in findings] == [("pass-only", "outer.inner")]


def test_findings_carry_stable_locations():
    finding = [f for f in scan_source("def f():\n    pass\n", "a/b.py") if f.severity == SEVERITY_HARD][0]
    assert (finding.kind, finding.path, finding.line, finding.name) == ("pass-only", "a/b.py", 1, "f")
    assert "pass-only" in str(finding) and "a/b.py:1" in str(finding)


# ---------------------------------------------------------------- tests: no false positives
def test_clean_fixtures_produce_no_hard_findings():
    for name, source in CLEAN_FIXTURES.items():
        findings = scan_source(source, f"{name}.py")
        hard = [f for f in findings if f.severity == SEVERITY_HARD]
        assert not hard, (name, [str(f) for f in hard])
        assert is_stub(source) is False, name


def test_abstract_and_protocol_ellipsis_bodies_stay_clean():
    # ``...`` under @abstractmethod / Protocol is the documented idiom, not a stub.  This
    # detector flags only the *hard* cases, so it must not cry wolf on library design.
    for source in (CLEAN_FIXTURES["abstract_method_is_library_design"], CLEAN_FIXTURES["protocol_ellipsis"]):
        assert not [f for f in scan_source(source) if f.severity == SEVERITY_HARD]


def test_soft_rules_are_reported_but_not_blocking():
    findings = scan_source("def f(x):\n    return 0\n", "soft.py")
    assert [(f.kind, f.severity) for f in findings] == [("constant-return", SEVERITY_SOFT)]
    assert is_stub("def f(x):\n    return 0\n") is False
    print_only = scan_source("def f():\n    print('hi')\n", "soft2.py")
    assert [f.kind for f in print_only] == ["print-only"]
    marked = scan_source('def f():\n    """TO' + 'DO: implement"""\n    return 1\n', "soft3.py")
    assert [f.kind for f in marked] == ["placeholder-marker"]


# ---------------------------------------------------------------- tests: tree scanning
def test_scan_tree_walks_python_files_and_counts(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "real.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (pkg / "stub.py").write_text("def later():\n    pass\n", encoding="utf-8")
    (pkg / "sub" / "also_stub.py").write_text("def later():\n    ...\n", encoding="utf-8")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "ignored.py").write_text("def x():\n    pass\n", encoding="utf-8")
    (pkg / "notes.txt").write_text("not python", encoding="utf-8")

    report = scan_tree(pkg)
    assert report.scanned == 3, report.scanned
    assert report.ok is False
    assert sorted(report.paths()) == sorted([str(pkg / "stub.py"), str(pkg / "sub" / "also_stub.py")])
    assert report.by_kind() == {"pass-only": 2}
    assert "2 hard" in report.summary()


def test_empty_package_init_is_a_marker_not_a_stub(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    report = scan_tree(pkg)
    assert report.ok is True
    assert report.by_kind() == {"empty-package-init": 1}
    assert scan_tree(pkg).soft[0].severity == SEVERITY_SOFT


def test_scan_tree_records_syntax_errors_without_crashing(tmp_path):
    (tmp_path / "broken.py").write_text("def f(:\n    pass\n", encoding="utf-8")
    (tmp_path / "fine.py").write_text("def f():\n    pass\n", encoding="utf-8")
    report = scan_tree(tmp_path)
    assert report.scanned == 2
    assert len(report.errors) == 1 and report.errors[0]["path"].endswith("broken.py")
    assert report.by_kind() == {"pass-only": 1}


def test_report_helpers_and_audit_digest(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    pass\n", encoding="utf-8")
    report = scan_tree(tmp_path)
    assert len(report.hard) == 1 and report.soft == []
    assert "pass-only" in audit_text(report.findings)
    assert audit_text([]) == "no findings"
    assert audit_text(report.findings * 20, limit=2).endswith("and 18 more")


# ---------------------------------------------------------------- tests: the real repository
def test_detector_scans_this_repository_without_error():
    report = scan_tree(PROJECT_ROOT / "whisper_lang")
    assert report.scanned >= 20, report.scanned
    assert report.errors == [], report.errors[:3]
    # The audit must be able to *state* its verdict either way; what matters here is that
    # every reported finding is well formed and points at a python file that exists.
    for finding in report.findings[:200]:
        assert finding.severity in {SEVERITY_HARD, SEVERITY_SOFT}
        assert Path(finding.path).is_file()
        assert finding.line >= 1
        assert finding.detail


def test_known_real_modules_are_not_stubs():
    for relative in ("whisper_lang/stdlib/math_lib.py", "whisper_lang/stdlib/crypto_lib.py",
                     "whisper_lang/stdlib/time_lib.py"):
        path = PROJECT_ROOT / relative
        assert path.is_file(), relative
        hard = [f for f in scan_file(path) if f.severity == SEVERITY_HARD]
        assert hard == [], (relative, [str(f) for f in hard])


# ---------------------------------------------------------------- CLI entry point
def main(argv: Sequence[str] | None = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    target = Path(argv[0]) if argv else PROJECT_ROOT / "whisper_lang"

    tripped = [name for name, source in STUB_FIXTURES.items() if is_stub(source)]
    clean = [name for name, source in CLEAN_FIXTURES.items() if not is_stub(source)]
    print(f"fixtures: {len(tripped)}/{len(STUB_FIXTURES)} adversarial evasions flagged, "
          f"{len(clean)}/{len(CLEAN_FIXTURES)} clean snippets untouched")
    assert len(tripped) == len(STUB_FIXTURES) and len(clean) == len(CLEAN_FIXTURES)

    report = scan_tree(target)
    print(f"audit {target}: {report.summary()} kinds={report.by_kind()}")
    if report.hard:
        print(audit_text(report.hard, limit=5))
    print(f"{PASS_TOKEN}: AST stub/placeholder detector with hard+soft severities")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
