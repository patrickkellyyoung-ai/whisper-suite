"""APEX-062: a broken build is never reported as a successful build."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.build_runner import (  # noqa: E402
    BuildError,
    build_project,
    parse_diagnostics,
    run_build,
)


def test_real_failing_build_propagates_nonzero_exit(tmp_path):
    broken = tmp_path / "broken.py"
    broken.write_text("def f(:\n    pass\n", encoding="utf-8")
    result = run_build(tmp_path, [sys.executable, "-m", "py_compile", broken.name])

    assert result.ok is False
    assert isinstance(result.exit_code, int) and result.exit_code != 0
    assert result.timed_out is False
    assert result.tool_missing is False
    assert result.error and str(result.exit_code) in result.error
    assert "FAILED" in result.summary()
    assert any(d.severity == "error" for d in result.diagnostics)
    py_diags = [d for d in result.diagnostics if d.tool == "python"]
    assert py_diags and py_diags[0].file == "broken.py" and py_diags[0].line == 1
    payload = result.to_dict()
    assert payload["ok"] is False and payload["exit_code"] == result.exit_code


def test_real_passing_build_reports_success(tmp_path):
    good = tmp_path / "good.py"
    good.write_text("VALUE = 1\n", encoding="utf-8")
    result = run_build(tmp_path, [sys.executable, "-m", "py_compile", good.name])
    assert result.ok is True
    assert result.exit_code == 0
    assert result.diagnostics == []
    assert "succeeded" in result.summary()


def test_arbitrary_nonzero_exit_is_never_success(tmp_path):
    result = run_build(tmp_path, [sys.executable, "-c", "import sys; sys.exit(3)"])
    assert result.ok is False
    assert result.exit_code == 3
    assert result.diagnostics == []  # no diagnostics, still a failure


def test_timeout_is_a_failure_not_a_pass(tmp_path):
    result = run_build(
        tmp_path,
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout=1.0,
    )
    assert result.ok is False
    assert result.timed_out is True
    assert result.exit_code is None
    assert "timed out" in result.summary()


def test_missing_toolchain_is_a_failure(tmp_path):
    result = run_build(tmp_path, ["apex-tool-that-does-not-exist-xyz", "--build"])
    assert result.ok is False
    assert result.tool_missing is True
    assert result.exit_code is None
    assert "tool not found" in (result.error or "")


def test_bad_arguments_raise_instead_of_passing(tmp_path):
    with pytest.raises(BuildError):
        run_build(tmp_path, [])
    with pytest.raises(BuildError):
        run_build(tmp_path / "nope", [sys.executable, "-V"])
    with pytest.raises(BuildError):
        run_build(tmp_path, [sys.executable, "-V"], timeout=0)


def test_compiler_diagnostics_are_parsed():
    gcc = parse_diagnostics(
        'src/main.c:10:5: error: expected ";" before "}" token\n'
        "src/main.c:11:1: warning: unused variable 'x'\n"
        "make: *** [Makefile:4: all] Error 1\n"
    )
    assert len(gcc) == 2
    assert gcc[0].file == "src/main.c" and gcc[0].line == 10 and gcc[0].column == 5
    assert gcc[0].severity == "error"
    assert gcc[1].severity == "warning"

    rust = parse_diagnostics(
        "error[E0425]: cannot find value `x` in this scope\n"
        "  --> src/lib.rs:3:9\n"
        "warning: unused import: `std::fmt`\n"
        "  --> src/lib.rs:1:5\n"
    )
    assert [d.severity for d in rust] == ["error", "warning"]
    assert rust[0].code == "E0425"
    assert rust[0].file == "src/lib.rs" and rust[0].line == 3 and rust[0].column == 9
    assert rust[1].code is None and rust[1].line == 1

    py = parse_diagnostics(
        '  File "pkg/app.py", line 7, in <module>\n'
        "    raise ValueError(\"boom\")\n"
        "ValueError: boom\n"
    )
    assert len(py) == 1 and py[0].tool == "python"
    assert py[0].file == "pkg/app.py" and py[0].line == 7
    assert "ValueError: boom" in py[0].message

    assert parse_diagnostics("nothing to see here") == []


def test_output_cap_truncates_without_hiding_failure(tmp_path):
    noisy = "import sys\nsys.stderr.write('boom\\n' * 2000)\nsys.exit(1)\n"
    script = tmp_path / "noisy.py"
    script.write_text(noisy, encoding="utf-8")
    result = run_build(tmp_path, [sys.executable, script.name], max_output=500)
    assert result.ok is False and result.exit_code == 1
    assert result.output_truncated is True
    assert len(result.stderr) == 500


def test_build_project_detects_real_python_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "sample"\nversion = "0.1.0"\nrequires-python = ">=3.9"\n',
        encoding="utf-8",
    )
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")

    result = build_project(tmp_path, [sys.executable, "-m", "compileall", "-q", "pkg"])
    assert result.ok is True and result.exit_code == 0

    (tmp_path / "pkg" / "broken.py").write_text("def f(:\n", encoding="utf-8")
    broken = build_project(tmp_path, [sys.executable, "-m", "compileall", "-q", "pkg"])
    assert broken.ok is False
    assert broken.exit_code != 0
    assert any(d.severity == "error" for d in broken.diagnostics)


def test_build_project_without_a_buildable_repo_fails_loudly(tmp_path):
    result = build_project(tmp_path)
    assert result.ok is False
    assert result.tool_missing is True
    assert "no runnable build command" in (result.error or "")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("APEX_062 PASS: real builds run, compiler diagnostics are captured, and every "
              "non-zero exit / timeout / missing toolchain is reported as failure")
        print("APEX_062_OK")
    raise SystemExit(rc)
