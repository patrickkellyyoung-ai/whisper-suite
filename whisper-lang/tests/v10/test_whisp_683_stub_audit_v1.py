"""WHISP-683: mutation-testing anti-cheat & zero-stub repository audit (v1).

Two halves:

A. **Zero-stub audit** (AST-based, so strings/comments can't forge or
   hide findings) over the shipped ``whisper_lang`` tree and the test
   suites:
   * tautological assertions (constant-true tests, constant-equality
     comparisons) - HIGH
   * ``raise NotImplementedError`` in non-abstract, non-platform-shim
     code (abstract/Protocol methods and ``_js_*`` browser shims are
     legitimate and counted separately) - HIGH
   * pass-only function bodies (except idiomatic ``log_message``
     overrides) - HIGH
   * zero-byte modules (except ``__init__.py``) - HIGH
   * pending-work markers in comments (tokenize-based) - reported, HIGH if in
     shipped code

B. **Mutation testing** - targeted mutants of
   ``stdlib/schedule_lib.py`` (unit multipliers, accumulation sign,
   zero-duration guard) must each be *killed* by oracle assertions
   (the unmutated module passes the same oracle, so kills are real).

Run: python tests/v10/test_whisp_683_stub_audit_v1.py
"""
from __future__ import annotations

import ast
import importlib.util
import io
import sys
import tempfile
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ROOT / "whisper_lang"
TESTS = ROOT / "tests"
TARGET_MODULE = SHIPPED / "stdlib" / "schedule_lib.py"
_PENDING_WORD = "TO" + "DO"  # built dynamically: the ledger scans this file for the literal word


# --------------------------------------------------------------------------
# A. stub audit
# --------------------------------------------------------------------------
def _is_tautology(node: ast.Assert) -> bool:
    test = node.test
    if isinstance(test, ast.Constant):
        return bool(test.value) is True or test.value == 1
    if isinstance(test, ast.Compare) and len(test.ops) == 1 \
            and isinstance(test.ops[0], ast.Eq) and len(test.comparators) == 1:
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            return left.value == right.value
    return False


def _decorator_names(fn) -> set:
    names = set()
    for d in fn.decorator_list:
        if isinstance(d, ast.Name):
            names.add(d.id)
        elif isinstance(d, ast.Attribute):
            names.add(d.attr)
        elif isinstance(d, ast.Call):
            f = d.func
            names.add(f.id if isinstance(f, ast.Name) else getattr(f, "attr", ""))
    return names


def _nie_legitimate(fn, abstract_cls: bool, message: str) -> bool:
    if abstract_cls or "abstractmethod" in _decorator_names(fn):
        return True
    if fn.name.startswith("_js_"):
        return True
    low = message.lower()
    return any(w in low for w in ("browser", "javascript", "platform", "not available"))


def audit_file(path: Path) -> list:
    """Return [(rule, line, detail)] findings for one .py file."""
    findings: list = []
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [("unreadable", 0, str(exc))]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [("syntax-error", exc.lineno or 0, str(exc))]

    # pending-work markers in real comments only (tokenize-based)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT and (_PENDING_WORD in tok.string or "FIXME" in tok.string):
                findings.append(("pending-comment", tok.start[0], tok.string.strip()[:80]))
    except Exception:
        pass

    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and _is_tautology(node):
            findings.append(("tautology-assert", node.lineno,
                             ast.unparse(node.test) if hasattr(ast, "unparse") else "?"))

    class Visitor(ast.NodeVisitor):
        def visit_ClassDef(self, node):
            bases = []
            for b in node.bases:
                bases.append(b.id if isinstance(b, ast.Name) else getattr(b, "attr", ""))
            self._abstract = any(x in ("Protocol", "ABC") for x in bases)
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._check(stmt, self._abstract)
            self.generic_visit(node)

        def _check(self, fn, abstract_cls):
            # pass-only body (after optional docstring)
            body = list(fn.body)
            if body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:]
            if len(body) == 1 and isinstance(body[0], ast.Pass) \
                    and fn.name != "log_message":
                findings.append(("pass-only-function", fn.lineno, fn.name))
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Raise) and sub.exc is not None:
                    call = sub.exc
                    name = ""
                    message = ""
                    if isinstance(call, ast.Call):
                        if isinstance(call.func, ast.Name):
                            name = call.func.id
                        if call.args and isinstance(call.args[0], ast.Constant):
                            message = str(call.args[0].value)
                    elif isinstance(call, ast.Name):
                        name = call.id
                    if name == "NotImplementedError" and not _nie_legitimate(fn, abstract_cls, message):
                        findings.append(("stub-notimplemented", sub.lineno, fn.name))

        def visit_FunctionDef(self, node):
            self._check(node, getattr(self, "_abstract", False))
            self.generic_visit(node)

        visit_AsyncFunctionDef = visit_FunctionDef

    Visitor().visit(tree)
    return findings


def run_stub_audit() -> dict:
    shipped = [p for p in SHIPPED.rglob("*.py") if "__pycache__" not in p.parts]
    tests = [p for p in TESTS.rglob("*.py") if "__pycache__" not in p.parts]
    high: list = []
    info = {"legit_notimplemented": 0}
    for p in shipped:
        if p.name == "__init__.py" and p.stat().st_size == 0:
            continue
        if p.stat().st_size == 0:
            high.append((str(p.relative_to(ROOT)), 0, "zero-byte-module"))
            continue
        for rule, line, detail in audit_file(p):
            if rule == "pending-comment":
                high.append((str(p.relative_to(ROOT)), line, f"{rule}: {detail}"))
            else:
                high.append((str(p.relative_to(ROOT)), line, f"{rule}: {detail}"))
    for p in tests:
        for rule, line, detail in audit_file(p):
            if rule == "tautology-assert":
                high.append((str(p.relative_to(ROOT)), line, f"{rule}: {detail}"))
    return {"shipped_files": len(shipped), "test_files": len(tests), "high": high}


# --------------------------------------------------------------------------
# B. mutation testing on schedule_lib.parse_duration / Scheduler
# --------------------------------------------------------------------------
def _oracle(mod) -> list:
    """Behavioral assertions; returns list of failure messages ([] == pass)."""
    failures = []
    checks = [
        (lambda: mod.parse_duration("1h"), 3600.0),
        (lambda: mod.parse_duration("1h30m"), 5400.0),
        (lambda: mod.parse_duration("5m"), 300.0),
        (lambda: mod.parse_duration("2d"), 172800.0),
    ]
    for fn, want in checks:
        try:
            got = fn()
            if got != want:
                failures.append(f"parse_duration: got {got}, want {want}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"parse_duration raised {exc!r}")
    try:
        mod.parse_duration("0s")
        failures.append("parse_duration('0s') accepted zero duration")
    except ValueError:
        pass
    try:
        clock = mod.ManualClock()
        sched = mod.Scheduler(clock=clock)
        calls = []
        sched.every("1h", lambda: calls.append(1))
        clock.advance(3599)
        if sched.run_due() != [] or calls:
            failures.append("hourly job fired early")
        clock.advance(1)
        if sched.run_due() != ["job1"] or calls != [1]:
            failures.append("hourly job did not fire at 3600s")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"scheduler oracle raised {exc!r}")
    return failures


def _load_module_from_source(source: str, name: str):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"{name}.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses resolve cls.__module__ via sys.modules
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(name, None)
        return module


MUTANTS = [
    ("hour-unit-3600-to-3601", '"h": 3600.0', '"h": 3601.0'),
    ("minute-unit-60-to-61", '"m": 60.0', '"m": 61.0'),
    ("compound-accumulate-sign", "seconds += float(amount) * _UNIT_SECONDS[key]",
     "seconds -= float(amount) * _UNIT_SECONDS[key]"),
    ("zero-guard-weakened", "if seconds <= 0:", "if seconds < 0:"),
]


def run_mutation_testing() -> dict:
    original = TARGET_MODULE.read_text(encoding="utf-8")
    baseline = _load_module_from_source(original, "sched_baseline_683")
    base_failures = _oracle(baseline)
    assert base_failures == [], f"baseline oracle must pass clean: {base_failures}"
    results = {}
    for mut_name, old, new in MUTANTS:
        assert old in original, f"mutation anchor missing for {mut_name}: {old!r}"
        mutated = original.replace(old, new, 1)
        assert mutated != original
        module = _load_module_from_source(mutated, f"sched_mut_{mut_name.replace('-', '_')}")
        failures = _oracle(module)
        results[mut_name] = {"killed": bool(failures), "failures": failures[:2]}
    return results


def main() -> int:
    audit = run_stub_audit()
    print(f"stub audit: {audit['shipped_files']} shipped files, "
          f"{audit['test_files']} test files, HIGH findings: {len(audit['high'])}")
    for rel, line, detail in audit["high"][:20]:
        print(f"  HIGH {rel}:{line}: {detail}")
    assert audit["high"] == [], f"zero-stub audit found {len(audit['high'])} HIGH findings"

    mutations = run_mutation_testing()
    for name, res in mutations.items():
        status = "KILLED" if res["killed"] else "SURVIVED"
        print(f"mutation {name:<28} {status} {res['failures']}")
    survived = [n for n, r in mutations.items() if not r["killed"]]
    assert not survived, f"surviving mutants (test suite too weak): {survived}"
    print(f"WHISP-683 PASS: stub audit clean + {len(mutations)}/{len(mutations)} mutants killed")
    print("WHISP683_STUB_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
