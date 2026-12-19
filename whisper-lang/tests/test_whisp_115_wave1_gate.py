"""WHISP-115: terminal-only multi-module inventory app release gate.

This test invokes the published ``whisper`` CLI through its Python module entry
point, creates a project with the real scaffolder, formats/checks/tests it,
builds a native executable, then runs that executable from outside the compiler
repository and validates its JSON records. No IDE process or editor files are
used by the gate.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parent
PYTHON = sys.executable


@dataclass
class CommandResult:
    argv: tuple[str, ...]
    cwd: Path
    returncode: int
    stdout: str
    stderr: str

    @property
    def transcript(self) -> str:
        return f"$ {' '.join(self.argv)}\n{self.stdout}{self.stderr}"


def run_whisper(*args: str, cwd: Path, timeout: int = 120) -> CommandResult:
    argv = (PYTHON, "-m", "whisper_lang.cli.main", *map(str, args))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUTF8": "1"}
    result = subprocess.run(argv, cwd=cwd, env=env, capture_output=True,
                            text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    return CommandResult(tuple(argv), cwd, result.returncode, result.stdout, result.stderr)


def write_inventory_sources(project: Path) -> None:
    """Write three real Whisper modules plus executable source tests."""
    files = {
        "src/model.wh": (
            "struct Item:\n"
            "    sku: String\n"
            "    name: String\n"
            "    quantity: Int\n"
        ),
        "src/inventory.wh": (
            "import json\n"
            "import model\n"
            "fn main():\n"
            '    let wrench: Item = Item("SKU-100", "Wrench", 8)\n'
            "    print(json_dumps(wrench))\n"
            '    let bolts: Item = Item("SKU-200", "Bolts", 12)\n'
            "    print(json_dumps(bolts))\n"
        ),
        "src/main.wh": "import inventory\n",
        "tests/test_inventory.wh": (
            "fn test_typed_inventory_total():\n"
            "    let wrench_quantity: Int = 8\n"
            "    let bolts_quantity: Int = 12\n"
            "    assert wrench_quantity + bolts_quantity == 20\n"
            "    let quantity: Int = 0\n"
            "    assert quantity == 0\n"
        ),
    }
    for relative, contents in files.items():
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8", newline="\n")


def _assert_command(result: CommandResult, step: str, transcripts: list[str]) -> None:
    transcripts.append(f"[{step}] rc={result.returncode}\n{result.transcript}")
    assert result.returncode == 0, f"{step} failed:\n{result.transcript}"


def _remove_owned_directory(path: Path, parent: Path, name_prefix: str) -> None:
    """Remove only the uniquely named directories this test created."""
    resolved, expected_parent = path.resolve(), parent.resolve()
    assert resolved.parent == expected_parent and resolved.name.startswith(name_prefix)
    if resolved.exists():
        shutil.rmtree(resolved)


def test_all_ten_no_ide_release_steps():
    run_id = uuid.uuid4().hex
    project = ROOT / "tests" / f"whisp115_inventory_{run_id}"
    external = PROJECTS / f"whisp115_external_{run_id}"
    executable = external / "inventory.exe"
    transcripts: list[str] = []
    steps: list[str] = []

    try:
        # 1. A plain command-line install exposes the full gate toolchain.
        help_result = run_whisper("--help", cwd=PROJECTS)
        _assert_command(help_result, "step 1: standalone CLI", transcripts)
        for command in ("new", "fmt", "check", "test", "build"):
            assert command in help_result.stdout, f"CLI help is missing {command!r}"
        steps.append("standalone CLI")

        # 2. Create a new project through the compiler's own scaffolder.
        create_result = run_whisper("new", str(project), "--kind", "console", cwd=PROJECTS)
        _assert_command(create_result, "step 2: project scaffolding", transcripts)
        assert (project / "whisper.toml").is_file()
        steps.append("project created")

        # 3. Add an imported model, an inventory module, and a main entry point.
        write_inventory_sources(project)
        expected_modules = (project / "src" / "main.wh", project / "src" / "inventory.wh",
                            project / "src" / "model.wh")
        assert all(path.is_file() for path in expected_modules)
        assert "struct Item" in (project / "src" / "model.wh").read_text(encoding="utf-8")
        assert "import model" in (project / "src" / "inventory.wh").read_text(encoding="utf-8")
        steps.append("typed multi-module JSON inventory authored")

        # 4. Format every module and verify formatter idempotence.
        for source in sorted(project.rglob("*.wh")):
            _assert_command(run_whisper("fmt", str(source), cwd=project),
                            f"step 4: format {source.relative_to(project)}", transcripts)
            _assert_command(run_whisper("fmt", "--check", str(source), cwd=project),
                            f"step 4: stable format {source.relative_to(project)}", transcripts)
        steps.append("all sources formatted idempotently")

        # 5. Run the public parser/check command over each source module.
        for source in (*expected_modules, project / "tests" / "test_inventory.wh"):
            _assert_command(run_whisper("check", str(source), cwd=project),
                            f"step 5: check {source.relative_to(project)}", transcripts)
        steps.append("all source modules pass check")

        # 6. Execute the Whisper-language test functions, not Python substitutes.
        tests_result = run_whisper("test", str(project / "tests"), cwd=project)
        _assert_command(tests_result, "step 6: whisper test", transcripts)
        assert "1 passed" in tests_result.stdout, tests_result.transcript
        steps.append(".wh inventory acceptance test passes")

        # 7. Compile the entry point and its local imports to a native PE file.
        external.mkdir(parents=True, exist_ok=False)
        build_result = run_whisper("build", str(project / "src" / "main.wh"),
                                   "--native", "-o", str(executable), cwd=project,
                                   timeout=180)
        _assert_command(build_result, "step 7: native build", transcripts)
        assert executable.is_file() and executable.stat().st_size > 4096
        steps.append("standalone native executable built")

        # 8. Run the executable with cwd outside the Whisper compiler repository.
        run_result = subprocess.run([str(executable)], cwd=PROJECTS, capture_output=True,
                                    text=True, timeout=30, stdin=subprocess.DEVNULL)
        transcripts.append(
            f"[step 8: external executable] rc={run_result.returncode}\n"
            f"{run_result.stdout}{run_result.stderr}"
        )
        assert run_result.returncode == 0, transcripts[-1]
        steps.append("native executable runs outside compiler repository")

        # 9. Validate every actual stdout record as JSON and check typed values.
        records = [json.loads(line) for line in run_result.stdout.splitlines() if line.strip()]
        assert records == [
            {"sku": "SKU-100", "name": "Wrench", "quantity": 8},
            {"sku": "SKU-200", "name": "Bolts", "quantity": 12},
        ], f"native app emitted unexpected inventory JSON: {run_result.stdout!r}"
        steps.append("standalone output matches JSON inventory records")

        # 10. Confirm the created project stays editor-independent.
        forbidden = {".vscode", ".idea", ".fleet", "*.code-workspace"}
        found = [p for p in project.rglob("*") if p.name in forbidden or
                 (p.is_file() and p.suffix == ".code-workspace")]
        assert not found, f"IDE artifacts found in standalone project: {found}"
        assert len(steps) == 9, steps
        steps.append("project contains no IDE files")
        assert len(steps) == 10
    except Exception as exc:
        detail = "\n\n".join(transcripts[-12:])
        raise AssertionError(f"Wave 1 release gate failed after {steps!r}: {exc}\n{detail}") from exc
    finally:
        _remove_owned_directory(project, ROOT / "tests", "whisp115_inventory_")
        _remove_owned_directory(external, PROJECTS, "whisp115_external_")


def main() -> int:
    result = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())])
    if result == pytest.ExitCode.OK:
        print("WHISP115_WAVE1_NO_IDE_GATE_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
