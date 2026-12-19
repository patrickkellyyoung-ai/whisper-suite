"""WHISP2-054: execute the self-host emitter and its output in the real VM."""
from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "selfhost" / "bytecode_emit.wh"
TOKEN = "WHISP2_054_R2_OK"


def test_selfhost_emitter_runs_and_vm_executes_emitted_program():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT.parent, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout
    lines = result.stdout.splitlines()
    assert lines[-1] == TOKEN
    bytecode = json.loads(lines[-2])
    vm_module = runpy.run_path(str(ROOT / "whisper_lang" / "selfhost" / "vm_exec.wh"))
    machine = vm_module["Machine"]([tuple(instruction) for instruction in bytecode])
    assert machine.run() == 428
    assert machine.halted and machine.steps == 8
    assert machine.stack == []


def test_emitter_source_covers_operands_ops_termination_and_failures():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for feature in ("fn emit_program", "fn operand_register", "fn finish_value",
                    "fn rejects_invalid_source", "operator must be +, - or *",
                    "undefined variable or invalid integer operand", "register limit exceeded"):
        assert feature in source


def main() -> int:
    import pytest
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("WHISP2_054_R2_TESTS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
