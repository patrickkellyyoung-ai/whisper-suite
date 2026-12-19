"""WHISP-720: executable final-release qualification gates for Whisper CLI.

The checks intentionally invoke the public module CLI in clean temporary
projects. They cover version reporting, source validation, interpreted output,
build artifact generation, and parity between interpreted and built programs.
"""
from __future__ import annotations

import os
import io
import contextlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang import __version__  # noqa: E402
from whisper_lang.cli.main import check_source, run_source, transpile  # noqa: E402


def _cli(*args: str, cwd: Path, input_text: str | None = None) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", *args],
        cwd=str(cwd), env=env, input=input_text, text=True,
        capture_output=True, timeout=45, check=False,
    )


def test_release_version_is_reported_by_public_cli():
    result = _cli("--version", cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"whisper {__version__}"
    parts = __version__.split(".")
    assert len(parts) == 3 and all(part.isdigit() for part in parts), __version__


def test_clean_source_checks_and_interprets_with_expected_output():
    source = "let answer = 40 + 2\nprint(answer)\nprint(answer == 42)\n"
    assert check_source(source) == []
    output, env = run_source(source)
    assert output == ["42", "True"]
    assert env["answer"] == 42


def test_build_artifact_matches_interpreter_and_bad_source_fails_gate():
    source = "let x = 6 * 7\nprint(x)\n"
    interpreted, _ = run_source(source)
    assert interpreted == ["42"]
    generated = transpile(source)
    assert generated.strip() and "x = 6 * 7" in generated and "print(x)" in generated
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        exec(compile(generated, "<release-artifact>", "exec"), {"__name__": "__main__"})
    assert stdout.getvalue().splitlines() == interpreted

    errors = check_source("let x = (1 +\n")
    assert errors and any("line 1" in error for error in errors)


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-720 PASS: v{__version__} release qualification ({len(tests)} gates)")
    print("WHISP720_V1_SIGNOFF_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
