"""Execute reference examples against the real standalone toolchain."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

REFERENCE = ROOT / "docs" / "REFERENCE.md"


def cli(*arguments, cwd):
    return subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", *map(str, arguments)],
        cwd=cwd, env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=30,
    )


def good(result):
    assert result.returncode == 0, result.stderr
    return result.stdout


def examples():
    text = REFERENCE.read_text(encoding="utf-8")
    return re.findall(r"```(whisper(?:-pyimport)?)\n(.*?)\n```", text, re.S)


def test_documented_arithmetic_example_checks_runs_and_builds_identically(tmp_path):
    source = examples()[0][1] + "\n"
    filename = tmp_path / "hello.wh"
    filename.write_text(source, encoding="utf-8")
    assert good(cli("check", filename, cwd=tmp_path)).strip() == "OK"
    output = good(cli("run", filename, cwd=tmp_path))
    assert output == "14\nWhisper\n"
    artifact = tmp_path / "build" / "hello.py"
    good(cli("build", filename, "-o", artifact, cwd=tmp_path))
    child = subprocess.run([sys.executable, str(artifact)], capture_output=True, text=True, timeout=20)
    assert child.returncode == 0, child.stderr
    assert child.stdout == output
    print("reference arithmetic: real run/build output", ascii(output))


def test_documented_arguments_and_nonzero_program_exit(tmp_path):
    filename = tmp_path / "args.wh"
    filename.write_text(examples()[1][1] + "\n", encoding="utf-8")
    result = cli("run", filename, "--", "one", "two", cwd=tmp_path)
    assert result.returncode == 3
    assert result.stdout == "2\n['one', 'two']\n" and not result.stderr
    artifact = tmp_path / "args.py"
    good(cli("build", filename, "-o", artifact, cwd=tmp_path))
    emitted = subprocess.run([sys.executable, str(artifact), "one", "two"],
                             capture_output=True, text=True, timeout=20)
    assert emitted.returncode == 3 and emitted.stdout == result.stdout


def test_documented_pyimport_example_uses_real_python_modules():
    language, source = examples()[2]
    assert language == "whisper-pyimport"
    assert execute_wh_with_pyimport(source) == 42.0


def test_documented_project_workflow_uses_real_cli_and_artifacts(tmp_path):
    good(cli("new", "hello", "--kind", "console", cwd=tmp_path))
    project = tmp_path / "hello"
    source = project / "src" / "main.wh"
    good(cli("pkg", "validate", project, cwd=tmp_path))
    good(cli("check", source, cwd=tmp_path))
    output = good(cli("run", source, cwd=tmp_path))
    assert output == "hello from hello\n42\n"
    assert "PASS" in good(cli("test", project / "tests", cwd=tmp_path))
    good(cli("fmt", source, "--check", cwd=tmp_path))
    good(cli("lint", source, cwd=tmp_path))
    artifact = project / "build" / "main.py"
    good(cli("build", source, "-o", artifact, cwd=tmp_path))
    emitted = subprocess.run([sys.executable, str(artifact)], capture_output=True, text=True, timeout=20)
    assert emitted.returncode == 0 and emitted.stdout == output
    print("reference project: new/validate/check/run/test/fmt/lint/build and artifact passed")


def test_documented_command_options_and_failure_statuses(tmp_path):
    for command in ("run", "build", "check", "repl", "test", "fmt", "lint", "pkg", "new", "lsp"):
        assert "usage:" in good(cli(command, "--help", cwd=tmp_path))
    bad_command = cli("does-not-exist", cwd=tmp_path)
    assert bad_command.returncode == 2 and "invalid choice" in bad_command.stderr
    missing = cli("check", tmp_path / "absent.wh", cwd=tmp_path)
    assert missing.returncode == 1 and "no such file" in missing.stderr
    unsupported = tmp_path / "blocks.wh"
    unsupported.write_text("fn main():\n    return 42\n", encoding="utf-8")
    built = cli("build", unsupported, cwd=tmp_path)
    assert built.returncode == 1 and "subset" in built.stderr
    assert not unsupported.with_suffix(".py").exists()


def main():
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("WHISP-172 PASS: reference examples, argv/exit, pyimport and complete documented CLI workflow")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
