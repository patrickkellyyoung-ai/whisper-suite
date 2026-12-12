# APEX-065: failure diagnoser tests.
#
# Acceptance: cites exact source locations from pytest/traceback logs.
# All logs here are REAL: captured from actual subprocess runs of
# failing Python programs, a real pytest failure, a real SyntaxError,
# a real missing-module import, and synthetic rustc/node diagnostics.
#
# Run: python tests/test_apex_065_diagnoser.py
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.failure_diagnoser import diagnose, diagnose_file  # noqa: E402


def run_python(source: str, td: Path, name: str = "prog.py") -> tuple[int, str, Path]:
    script = td / name
    script.write_text(source, encoding="utf-8")
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), script


# --------------------------------------------------------------------------
def test_real_traceback_exact_location():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        src = (
            "def boom():\n"          # 1
            "    raise ValueError('kaboom')\n"  # 2
            "\n"                     # 3
            "def middle():\n"        # 4
            "    return boom()\n"    # 5
            "\n"                     # 6
            "middle()\n"             # 7
        )
        rc, log, script = run_python(src, td)
        assert rc != 0 and "ValueError" in log
        diag = diagnose(log)
        assert diag.failures, log
        f = diag.failures[0]
        assert f.exception_type == "ValueError" and "kaboom" in f.message
        assert Path(f.file).name == "prog.py" and f.line == 2, f.to_dict()
        assert f.function == "boom"
        assert f.category == "RUNTIME", f.to_dict()
        assert diag.locations() == [(f.file, 2)]
        assert any("prog.py:2" in c and "ValueError" in c for c in diag.root_causes), diag.root_causes
        assert any("middle" in c for c in diag.root_causes) or len(diag.root_causes) >= 2


def test_real_syntax_error_and_missing_module():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        rc, log, _ = run_python("x = 1\ny = (\n", td, "broken.py")
        assert rc != 0
        diag = diagnose(log)
        syn = [f for f in diag.failures if f.category == "SYNTAX"]
        assert syn, diag.to_dict()
        assert Path(syn[0].file).name == "broken.py" and syn[0].line == 2, syn[0].to_dict()

        rc, log, _ = run_python("import definitely_missing_module_xyz\n", td, "imp.py")
        assert rc != 0
        diag = diagnose(log)
        dep = [f for f in diag.failures if f.category == "DEPENDENCY"]
        assert dep, diag.to_dict()
        assert any("definitely_missing_module_xyz" in c for c in diag.root_causes), diag.root_causes


def test_real_pytest_failure_log():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        (td / "test_sample.py").write_text(
            "def test_ok():\n    assert 1 == 1\n\n"
            "def test_bad():\n    assert 1 == 2, 'one is not two'\n", encoding="utf-8")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", str(td / "test_sample.py")],
                              capture_output=True, text=True, timeout=300, cwd=ROOT)
        log = (proc.stdout or "") + (proc.stderr or "")
        diag = diagnose(log)
        assert diag.failures, log
        cats = diag.categories
        assert cats.get("TEST_ASSERTION", 0) >= 1, diag.to_dict()
        locs = [p.split(":")[0] for p, _ in diag.locations()]
        assert any(p.endswith("test_sample.py") for p in locs), diag.to_dict()
        assert any("test_bad" in (f.function or "") or "test_bad" in f.message
                   for f in diag.failures), diag.to_dict()


def test_rustc_and_node_diagnostic_formats():
    rust_log = (
        "error[E0308]: mismatched types\n"
        "  --> src/main.rs:12:24\n"
        "   |\n"
        "12 |     let x: i32 = \"hi\";\n"
        "src/main.rs:12:24: error: mismatched types\n"
    )
    diag = diagnose(rust_log)
    rust_failures = [f for f in diag.failures if f.exception_type == "rustc::error"]
    assert len(rust_failures) == 1, diag.to_dict()
    f = rust_failures[0]
    assert (f.file, f.line, f.col, f.category) == ("src/main.rs", 12, 24, "SYNTAX")

    node_log = (
        "node:internal/modules/cjs/loader\n"
        "Error: Cannot find module 'left-pad'\n"
        "    at Function.execute (node:internal/modules/cjs/loader:1085:15)\n"
        "    at Object.<anonymous> (/app/index.js:3:14)\n"
    )
    diag = diagnose(node_log)
    assert diag.failures, diag.to_dict()
    files = {f.file for f in diag.failures if f.file}
    assert any(str(f).endswith("index.js") for f in files), files


def test_diagnose_file_and_clean_log():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        rc, log, _ = run_python("raise RuntimeError('disk gone')\n", td, "boom.py")
        log_path = td / "out.log"
        log_path.write_text(log, encoding="utf-8")
        diag = diagnose_file(log_path)
        assert diag.failures and diag.failures[0].exception_type == "RuntimeError"
        assert diag.failures[0].line == 1

    clean = diagnose("all tests passed\nOK\n")
    assert clean.failures == [] and clean.root_causes == [] and clean.categories == {}


def test_classifier_integration_categories():
    for text, expected in (
        ("Traceback (most recent call last):\n  File \"a.py\", line 3, in f\n    pass\nTimeoutError: timed out after 30s\n", "TIMEOUT"),
        ("ModuleNotFoundError: No module named 'yaml'\n", "DEPENDENCY"),
    ):
        diag = diagnose(text)
        assert diag.categories.get(expected, 0) >= 1, (expected, diag.to_dict())


test_real_traceback_exact_location()
test_real_syntax_error_and_missing_module()
test_real_pytest_failure_log()
test_rustc_and_node_diagnostic_formats()
test_diagnose_file_and_clean_log()
test_classifier_integration_categories()

print("APEX-065 PASS: diagnoser extracts exact file/line/exception + ranked root causes from real pytest/traceback/rustc logs")
print("APEX065_DIAGNOSER_OK")
