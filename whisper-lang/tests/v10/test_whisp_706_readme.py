"""Executable integration check for the repository's README quick start."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
TOKEN = "WHISP_706_README_PASS"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
    )


def test_documented_quickstart_commands_build_and_run_real_source() -> None:
    readme = README.read_text(encoding="utf-8")
    assert "python -m whisper_lang.cli.main check hello.wh" in readme
    assert "python -m whisper_lang.cli.main run hello.wh" in readme
    assert "python -m whisper_lang.cli.main build hello.wh --output hello.py" in readme
    assert "let answer = 6 * 7" in readme
    assert "print(answer)" in readme

    work = ROOT / "target" / "whisp706_readme"
    work.mkdir(parents=True, exist_ok=True)
    source = work / "hello.wh"
    artifact = work / "hello.py"
    source.write_text('let answer = 6 * 7\nprint("Hello from Whisper")\nprint(answer)\n', encoding="utf-8")

    checked = _run_cli("check", source)
    assert checked.returncode == 0, checked.stderr
    interpreted = _run_cli("run", source)
    assert interpreted.returncode == 0, interpreted.stderr
    assert interpreted.stdout.splitlines() == ["Hello from Whisper", "42"]

    built = _run_cli("build", source, "--output", artifact)
    assert built.returncode == 0, built.stderr
    assert artifact.is_file() and artifact.stat().st_size > 0
    standalone = subprocess.run(
        [sys.executable, str(artifact)], cwd=ROOT,
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert standalone.returncode == 0, standalone.stderr
    assert standalone.stdout.splitlines() == ["Hello from Whisper", "42"]


def test_benchmark_numbers_match_the_checked_in_measurement_report() -> None:
    report_path = ROOT / "benchmarks" / "whisper_v1_startup_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    readme = README.read_text(encoding="utf-8")
    measures = report["measurements"]
    assert report["verification"]["program_output_matches_expected"] is True
    assert "93.7535 ms" in readme
    assert f"{measures['whisper_cli_build_process']['median_ms']:.4f} ms" in readme
    assert f"{measures['whisper_cli_version_startup']['median_ms']:.4f} ms" in readme
    assert f"{measures['compiled_python_program_startup']['median_ms']:.4f} ms" in readme


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
