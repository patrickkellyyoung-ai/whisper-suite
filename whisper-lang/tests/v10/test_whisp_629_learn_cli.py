"""Execute genuine lessons, user solutions, and interactive standalone CLI."""
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.tools.learn_cli import LESSONS, LessonError, verify_lesson


@pytest.mark.parametrize("number", range(1, 7))
def test_each_builtin_lesson_executes_actual_parser_and_vm(number):
    assert verify_lesson(number) == LESSONS[number - 1].expected


def test_real_alternative_solution_and_wrong_output():
    assert verify_lesson(1, "fn main():\n    let answer = 40\n    return answer + 2\n") == 42
    with pytest.raises(LessonError, match="expects"):
        verify_lesson(1, "fn main():\n    return 41\n")
    with pytest.raises(LessonError):
        verify_lesson(4, "fn main():\n    return 1\n")
    with pytest.raises(NameError):
        verify_lesson(1, "fn main():\n    return missing_name\n")


def run_cli(*args, input=None):
    return subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "learn", *args],
                          cwd=ROOT, input=input, capture_output=True, text=True, timeout=10)


def test_all_lessons_and_interactive_quit_execute_real_cli():
    result = run_cli("--all")
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("Verified lesson") == 6 and "Tutorial complete" in result.stdout
    result = run_cli(input="\nq\n")
    assert result.returncode == 0 and "Verified lesson 1" in result.stdout
    assert "Verified lesson 2" not in result.stdout and "Tutorial complete" not in result.stdout
    result = run_cli(input="")
    assert result.returncode == 1 and "EOFError" in result.stderr


def test_user_file_solution_and_errors_are_not_success(tmp_path):
    path = tmp_path / "solution.wh"
    path.write_text("fn main():\n    return 21 + 21\n")
    result = run_cli("--lesson", "1", "--check", str(path))
    assert result.returncode == 0 and "verified: 42" in result.stdout
    path.write_text("fn main():\n    return 0\n")
    result = run_cli("--lesson", "1", "--check", str(path))
    assert result.returncode == 1 and "expects 42" in result.stderr
    assert run_cli("--check", str(path)).returncode != 0
    assert run_cli("--lesson", "999").returncode != 0
    result = run_cli("--list")
    assert result.returncode == 0 and "Python interop" in result.stdout


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-629 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
