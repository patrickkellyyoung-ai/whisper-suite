import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.runtime.env import RuntimeEnvironment, RuntimeEnvironmentError, RuntimeExit, exit_program


def whisper(*args, cwd, **changes):
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf-8"}
    environment.update(changes)
    return subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", *args], cwd=cwd,
                          env=environment, capture_output=True, text=True, encoding="utf-8", timeout=30)


def test_real_wh_program_receives_cli_arguments_without_reparsing(tmp_path):
    source = tmp_path / "args.wh"
    source.write_text("print(argc)\nprint(argv)\nprint(program_name)\n", encoding="utf-8")
    arguments = ["spaced argument", "", "--literal", "snowman:\u2603"]
    result = whisper("run", str(source), "--", *arguments, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0] == "4"
    assert ast.literal_eval(lines[1]) == arguments
    assert lines[2] == str(source)
    no_args = whisper("run", str(source), cwd=tmp_path)
    assert no_args.returncode == 0, no_args.stderr
    assert no_args.stdout.splitlines()[:2] == ["0", "[]"]
    print("real .wh argv:", ascii(ast.literal_eval(lines[1])), "argc:", lines[0])


def test_real_process_environment_and_owned_snapshots(tmp_path):
    environment = {**os.environ, "PYTHONPATH": str(ROOT), "WHISP_078_VALUE": "forwarded-value"}
    result = subprocess.run(
        [sys.executable, "-c",
         "from whisper_lang.runtime.env import RuntimeEnvironment;print(RuntimeEnvironment.from_process().getenv('WHISP_078_VALUE'))"],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "forwarded-value"
    arguments, variables = ["one"], {"WHISP_078_VALUE": "initial"}
    runtime = RuntimeEnvironment.from_process(arguments, environ=variables, program_name="app.wh")
    arguments.append("later")
    variables["WHISP_078_VALUE"] = "changed"
    assert runtime.argv == ("one",) and runtime.argc == 1
    assert runtime.getenv("WHISP_078_VALUE") == "initial"
    assert runtime.getenv("MISSING_WHISP_078") is None
    bindings = runtime.bindings()
    bindings["argv"].append("local")
    bindings["env"]["WHISP_078_VALUE"] = "local"
    assert runtime.getenv("WHISP_078_VALUE") == "initial" and runtime.argv == ("one",)


def test_wh_exit_preserves_prior_output_and_stops_execution(tmp_path):
    source = tmp_path / "exit.wh"
    for code in (0, 7, 255):
        source.write_text(f'print("before exit")\nexit({code})\nprint("unreachable")\n', encoding="utf-8")
        result = whisper("run", str(source), cwd=tmp_path)
        assert result.returncode == code, result.stderr
        assert result.stdout.splitlines() == ["before exit"]
        assert result.stderr == ""
    source.write_text("exit(-1)\n", encoding="utf-8")
    invalid = whisper("run", str(source), cwd=tmp_path)
    assert invalid.returncode == 1
    assert "exit code" in invalid.stderr and "Traceback" not in invalid.stderr


def test_built_program_forwards_arguments_and_clean_exit_status(tmp_path):
    source, built = tmp_path / "build.wh", tmp_path / "built.py"
    source.write_text('print(argc)\nprint(argv)\nexit(7)\nprint("unreachable")\n', encoding="utf-8")
    result = whisper("build", str(source), "-o", str(built), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    standalone = subprocess.run([sys.executable, str(built), "one two", "--keep"],
                                cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert standalone.returncode == 7
    assert standalone.stdout.splitlines()[0] == "2"
    assert ast.literal_eval(standalone.stdout.splitlines()[1]) == ["one two", "--keep"]
    assert "unreachable" not in standalone.stdout and standalone.stderr == ""


def test_runtime_rejects_invalid_exit_codes_and_environment_values():
    for code in (True, -1, 256, 1.5, "7"):
        with pytest.raises(RuntimeEnvironmentError):
            exit_program(code)
    with pytest.raises(RuntimeExit) as exit_status:
        exit_program(4)
    assert exit_status.value.code == 4
    for args, variables in (("not-an-argv", {}), (["bad\0arg"], {}),
                            ([], {"": "bad"}), ([], {"BAD=NAME": "value"}),
                            ([], {"VALID": "bad\0value"})):
        with pytest.raises(RuntimeEnvironmentError):
            RuntimeEnvironment.from_process(args, environ=variables)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
