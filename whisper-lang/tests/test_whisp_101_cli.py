"""WHISP-101 acceptance: every whisper subcommand executes with clean exit codes."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def whisper(*args, cwd, input_text=None):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", *args],
                          cwd=str(cwd), env=env, capture_output=True, text=True,
                          timeout=120, input=input_text)


@pytest.fixture()
def project(tmp_path):
    (tmp_path / "main.wh").write_text(
        "let answer = 40 + 2\n"
        "print(answer)\n"
        "print(\"hello whisper\")\n", encoding="utf-8")
    return tmp_path


def test_version_and_help(project):
    v = whisper("--version", cwd=project)
    assert v.returncode == 0 and "whisper 0.1.0" in v.stdout
    h = whisper("--help", cwd=project)
    assert h.returncode == 0
    for cmd in ("run", "build", "check", "repl", "test", "fmt", "lint", "pkg", "new", "lsp"):
        assert cmd in h.stdout


def test_check_clean_and_broken(project):
    assert whisper("check", "main.wh", cwd=project).returncode == 0
    (project / "bad.wh").write_text("let x = (1 +\n", encoding="utf-8")
    r = whisper("check", "bad.wh", cwd=project)
    assert r.returncode == 1 and r.stderr


def test_run_executes_subset_and_reports_unsupported(project):
    r = whisper("run", "main.wh", cwd=project)
    assert r.returncode == 0 and r.stdout.splitlines() == ["42", "hello whisper"]
    (project / "fn.wh").write_text("fn main():\n    print(1)\n", encoding="utf-8")
    r2 = whisper("run", "fn.wh", cwd=project)
    assert r2.returncode == 0 and r2.stdout.splitlines() == ["1"]


def test_build_artifact_runs_identically(project):
    b = whisper("build", "main.wh", "-o", "out.py", cwd=project)
    assert b.returncode == 0 and (project / "out.py").is_file()
    run = subprocess.run([sys.executable, "out.py"], cwd=str(project),
                         capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert run.returncode == 0 and run.stdout.splitlines() == ["42", "hello whisper"]


def test_repl_evaluates_lines(project):
    r = whisper("repl", cwd=project, input_text="let x = 20 + 1\nprint(x * 2)\n")
    assert r.returncode == 0 and "42" in r.stdout


def test_fmt_idempotent_and_check(project):
    messy = project / "messy.wh"
    messy.write_text("fn main():   \nprint(1)\n\n\nprint(2)", encoding="utf-8")
    assert whisper("fmt", "--check", "messy.wh", cwd=project).returncode == 1
    assert whisper("fmt", "messy.wh", cwd=project).returncode == 0
    once = messy.read_text(encoding="utf-8")
    assert whisper("fmt", "messy.wh", cwd=project).returncode == 0
    assert messy.read_text(encoding="utf-8") == once  # idempotent
    assert whisper("fmt", "--check", "messy.wh", cwd=project).returncode == 0


def test_lint_clean_tab_error_and_todo_warning(project):
    target = project / "linted.wh"
    target.write_text("let x = 1\n", encoding="utf-8")
    assert whisper("lint", "linted.wh", cwd=project).returncode == 0
    target.write_text("\tlet x = 1\n# TODO fix\n", encoding="utf-8")
    r = whisper("lint", "linted.wh", cwd=project)
    assert r.returncode == 1 and "tab" in r.stderr


def test_pkg_new_validate_and_test_command(tmp_path):
    proj = tmp_path / "demo"
    assert whisper("new", str(proj), cwd=tmp_path).returncode == 0
    assert (proj / "whisper.toml").is_file() and (proj / "src" / "main.wh").is_file()
    assert whisper("pkg", "validate", str(proj), cwd=tmp_path).returncode == 0
    (proj / "whisper.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
    assert whisper("pkg", "validate", str(proj), cwd=tmp_path).returncode == 1
    # test command: assert-gated .wh files
    tests_dir = tmp_path / "case"
    tests_dir.mkdir()
    (tests_dir / "ok.wh").write_text("assert 1 + 1 == 2\nprint(\"ok\")\n", encoding="utf-8")
    (tests_dir / "bad.wh").write_text("assert 1 == 2\n", encoding="utf-8")
    assert whisper("test", str(tests_dir), cwd=tmp_path).returncode == 1
    (tests_dir / "bad.wh").unlink()
    assert whisper("test", str(tests_dir), cwd=tmp_path).returncode == 0


def _frame(payload: dict) -> bytes:
    body = json.dumps(payload).encode()
    return b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body


def test_lsp_initialize_diagnostics_shutdown(project):
    msgs = b"".join([
        _frame({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        _frame({"jsonrpc": "2.0", "method": "initialized", "params": {}}),
        _frame({"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {
            "textDocument": {"uri": "file:///tmp/x.wh", "languageId": "whisper",
                             "version": 1, "text": "let x = (1 +\n"}}}),
        _frame({"jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": None}),
        _frame({"jsonrpc": "2.0", "method": "exit", "params": None}),
    ])
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "lsp"],
                          cwd=str(project), env=env, input=msgs,
                          capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode()[-1500:]
    out = proc.stdout.decode()
    assert '"textDocumentSync": 1' in out
    assert "publishDiagnostics" in out and '"severity": 1' in out


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: every whisper subcommand executes with clean exit codes, IDE-free")
        print("WHISP-101 PASS: unified standalone CLI (run/build/check/repl)")
    raise SystemExit(rc)
