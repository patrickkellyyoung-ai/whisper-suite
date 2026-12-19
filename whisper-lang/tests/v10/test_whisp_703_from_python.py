"""Execute every actual .wh cheat-sheet block through the interpreter and CLI."""
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

DOCUMENT = ROOT / "docs" / "FROM_PYTHON.md"
EXPECTED = (42, "Hello, Whisper", 9, 42, True, 20, "Whisper", 12.0)


@pytest.mark.parametrize("index", range(8))
def test_each_documented_wh_program_runs_in_real_cli(index, tmp_path):
    programs = re.findall(r"```wh\s*\n(.*?)```", DOCUMENT.read_text(encoding="utf-8"), re.DOTALL)
    assert len(programs) == len(EXPECTED), "Keep documentation execution coverage synchronized"
    actual = execute_wh_with_pyimport(programs[index])
    assert type(actual) is type(EXPECTED[index]) and actual == EXPECTED[index]
    program = tmp_path / f"lesson_{index + 1}.wh"
    program.write_text(programs[index], encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "run", str(program)],
                         cwd=ROOT, capture_output=True, text=True, check=True, timeout=10)
    assert run.stdout.strip() == str(EXPECTED[index])


def test_unknown_names_are_real_failures_not_success(tmp_path):
    program = tmp_path / "invalid.wh"
    program.write_text("fn main():\n    return unknown_python_name\n", encoding="utf-8")
    with pytest.raises(NameError):
        execute_wh_with_pyimport(program.read_text())
    run = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "run", str(program)],
                         cwd=ROOT, capture_output=True, text=True, timeout=10)
    assert run.returncode != 0 and "unknown_python_name" in run.stderr


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-703 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
