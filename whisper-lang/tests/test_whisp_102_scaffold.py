"""WHISP-102 acceptance: scaffolded project immediately builds & runs."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.scaffold import scaffold_project, validate_name  # noqa: E402
from whisper_lang.cli.main import WhisperCLIError  # noqa: E402


def whisper(*args, cwd):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", *args],
                          cwd=str(cwd), env=env, capture_output=True, text=True,
                          timeout=120, stdin=subprocess.DEVNULL)


def test_console_project_runs_immediately(tmp_path):
    report = scaffold_project("demo-app", tmp_path, kind="console")
    root = report.root
    assert (root / "whisper.toml").is_file()
    assert (root / "src" / "main.wh").is_file()
    assert (root / "tests" / "test_main.wh").is_file()
    toml = (root / "whisper.toml").read_text(encoding="utf-8")
    assert 'name = "demo-app"' in toml and 'kind = "console"' in toml
    assert 'entry = "src/main.wh"' in toml

    assert whisper("check", "src/main.wh", cwd=root).returncode == 0
    run = whisper("run", "src/main.wh", cwd=root)
    assert run.returncode == 0 and "hello from demo-app" in run.stdout and "42" in run.stdout
    assert whisper("test", "tests", cwd=root).returncode == 0
    assert whisper("pkg", "validate", str(root), cwd=tmp_path).returncode == 0


def test_library_project_runs_immediately(tmp_path):
    report = scaffold_project("mylib", tmp_path, kind="library")
    root = report.root
    assert (root / "src" / "lib.wh").is_file()
    assert (root / "tests" / "test_lib.wh").is_file()
    run = whisper("run", "src/lib.wh", cwd=root)
    assert run.returncode == 0 and "hello from mylib" in run.stdout
    assert whisper("test", "tests", cwd=root).returncode == 0


def test_cli_new_console_and_library(tmp_path):
    r = whisper("new", "cliapp", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "cliapp" / "src" / "main.wh").is_file()
    r2 = whisper("new", "clilib", "--kind", "library", cwd=tmp_path)
    assert r2.returncode == 0, r2.stderr
    assert (tmp_path / "clilib" / "src" / "lib.wh").is_file()
    # Absolute path form (compat with pkg-style invocation).
    target = tmp_path / "absproj"
    r3 = whisper("new", str(target), cwd=tmp_path)
    assert r3.returncode == 0, r3.stderr
    assert (target / "src" / "main.wh").is_file()


def test_invalid_names_and_existing_destination(tmp_path):
    for bad in ("", "1abc", "Bad Name", "../escape", "UPPER"):
        with pytest.raises(WhisperCLIError):
            validate_name(bad)
    scaffold_project("taken", tmp_path)
    with pytest.raises(WhisperCLIError):
        scaffold_project("taken", tmp_path)
    # force regenerates scaffold-owned files deterministically
    (tmp_path / "taken" / "src" / "main.wh").write_text("tampered", encoding="utf-8")
    scaffold_project("taken", tmp_path, force=True)
    assert "hello from taken" in (tmp_path / "taken" / "src" / "main.wh").read_text()


def test_generation_is_deterministic(tmp_path):
    a = scaffold_project("det", tmp_path / "a")
    b = scaffold_project("det", tmp_path / "b")
    for rel in a.created:
        assert (a.root / rel).read_bytes() == (b.root / rel).read_bytes(), rel


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: console and library projects generate and immediately run")
        print("WHISP-102 PASS: project scaffolder (whisper new)")
    raise SystemExit(rc)
