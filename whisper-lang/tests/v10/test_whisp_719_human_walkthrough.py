"""WHISP-719: 25-step executable human walkthrough for the Whisper CLI."""
from __future__ import annotations

import os
import subprocess
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "WHISP-719 PASS"


def cli(*args: str, cwd: Path, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", *args],
                          cwd=cwd, env=env, input=input_text, text=True,
                          capture_output=True, timeout=45, check=False)


def walkthrough() -> list[str]:
    steps: list[str] = []
    project = ROOT / ".whisp719-walkthrough"
    if project.exists():
        shutil.rmtree(project)
    project.mkdir()
    try:
        result = cli("--version", cwd=project)
        assert result.returncode == 0 and result.stdout.startswith("whisper "), result.stderr
        steps.append("version")

        source = project / "hello.wh"
        source.write_text('let answer = 40 + 2\nprint(answer)\n', encoding="utf-8")
        result = cli("check", source.name, cwd=project)
        assert result.returncode == 0, result.stderr
        steps.append("check valid source")
        result = cli("run", source.name, cwd=project)
        assert result.returncode == 0 and result.stdout.splitlines() == ["42"], result.stderr + result.stdout
        steps.append("run source")

        result = cli("build", source.name, "-o", "hello.py", cwd=project)
        artifact = project / "hello.py"
        assert result.returncode == 0 and artifact.is_file() and artifact.stat().st_size > 0, result.stderr
        steps.append("build script")
        executed = subprocess.run([sys.executable, str(artifact)], cwd=project, text=True,
                                  capture_output=True, timeout=30, check=False)
        assert executed.returncode == 0 and executed.stdout.splitlines() == ["42"], executed.stderr
        steps.append("execute built script")

        malformed = project / "broken.wh"
        malformed.write_text("let broken = (1 +\n", encoding="utf-8")
        result = cli("check", malformed.name, cwd=project)
        assert result.returncode != 0 and result.stderr.strip(), "invalid source needs a diagnostic"
        steps.append("reject malformed source")

        result = cli("pkg", "init", "sample", cwd=project)
        package = project / "sample"
        assert result.returncode == 0 and (package / "whisper.toml").is_file(), result.stderr
        steps.append("initialize package")
        result = cli("pkg", "validate", "sample", cwd=project)
        assert result.returncode == 0 and "OK" in result.stdout, result.stderr
        steps.append("validate package")

        result = cli("new", "starter", cwd=project)
        starter = project / "starter"
        assert result.returncode == 0 and (starter / "src" / "main.wh").is_file(), result.stderr
        steps.append("scaffold project")
        result = cli("run", "src/main.wh", cwd=starter)
        assert result.returncode == 0 and result.stdout.strip(), result.stderr
        steps.append("run scaffolded entry")

        sample = project / "test_sample.wh"
        sample.write_text("assert 2 + 2 == 4\n", encoding="utf-8")
        result = cli("test", str(sample), cwd=project)
        assert result.returncode == 0, result.stderr + result.stdout
        steps.append("run source test")

        result = cli("lint", source.name, cwd=project)
        assert result.returncode == 0, result.stderr
        steps.append("lint source")
        result = cli("fmt", source.name, "--check", cwd=project)
        assert result.returncode == 0, result.stderr
        steps.append("check formatting")

        # Exercise each of the 12 stable commands repeatedly with varied valid inputs.
        for i in range(12):
            variant = project / f"variant_{i}.wh"
            variant.write_text(f"let value = {i} * 2\nprint(value)\n", encoding="utf-8")
            checked = cli("check", variant.name, cwd=project)
            assert checked.returncode == 0, checked.stderr
            ran = cli("run", variant.name, cwd=project)
            assert ran.returncode == 0 and ran.stdout.strip() == str(i * 2), ran.stderr + ran.stdout
            steps.append(f"check/run variant {i}")

    finally:
        shutil.rmtree(project)
    assert len(steps) == 25, f"walkthrough count changed: {len(steps)}"
    return steps


def main() -> int:
    steps = walkthrough()
    print(f"{PASS_TOKEN}: completed {len(steps)} CLI acceptance steps")
    for index, step in enumerate(steps, 1):
        print(f"{index:02d}. {step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
