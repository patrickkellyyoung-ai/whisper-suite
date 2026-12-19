import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil
import pytest

from whisper_lang.runtime.pyimport import execute_wh_with_pyimport
from whisper_lang.stdlib.os_lib import (
    Flag, FlagParseError, OSLibError, ProcessFailed, ProcessTimeout, parse_flags, run_capture,
)


def test_typed_flags_aliases_negative_numbers_and_terminator():
    schema = [Flag("count", "int", short="n", required=True),
              Flag("verbose", "bool", short="v"), Flag("name", default="default"),
              Flag("ratio", "float", default=0.5)]
    parsed = parse_flags(["-n", "-3", "-v", "--name=hello world", "--", "--literal"], schema)
    assert parsed.values == {"count": -3, "verbose": True, "name": "hello world", "ratio": 0.5}
    assert parsed.positionals == ("--literal",)
    assert parse_flags(["--no-verbose"], [Flag("verbose", "bool", default=True)]).values["verbose"] is False
    for arguments in (["--unknown"], ["--count", "bad"], ["--co", "2"], ["--count"]):
        with pytest.raises(FlagParseError):
            parse_flags(arguments, schema)
    with pytest.raises(FlagParseError):
        parse_flags(["--ratio", "nan"], schema)
    with pytest.raises(FlagParseError, match="duplicate"):
        parse_flags([], [Flag("verbose", "bool"), Flag("no-verbose")])


def test_real_subprocess_captures_exact_bytes_cwd_env_and_literal_metacharacters(tmp_path):
    marker = tmp_path / "must_not_exist"
    literal = f"; echo unsafe > {marker}"
    result = run_capture(
        [sys.executable, "-c",
         "import sys,os,json;print(json.dumps([sys.argv[1],os.getcwd(),os.environ['WHISP_095_VALUE']]));sys.stderr.buffer.write(b'err\\x00bytes')",
         literal],
        cwd=tmp_path, env={"WHISP_095_VALUE": "forwarded"},
    )
    assert result.ok and result.exit_code == 0
    assert json.loads(result.stdout_text()) == [literal, str(tmp_path), "forwarded"]
    assert result.stderr == b"err\x00bytes"
    assert not marker.exists()
    assert result.duration_ms > 0
    echoed = run_capture([sys.executable, "-c", "import sys;sys.stdout.buffer.write(sys.stdin.buffer.read())"],
                         input=b"binary\x00input")
    assert echoed.stdout == b"binary\x00input"
    print("real subprocess:", result.exit_code, "stderr bytes:", len(result.stderr))


def test_nonzero_launch_failures_and_timeout_are_explicit():
    argv = [sys.executable, "-c", "import sys;print('failure output');sys.exit(7)"]
    result = run_capture(argv)
    assert not result.ok and result.exit_code == 7
    with pytest.raises(ProcessFailed) as failed:
        run_capture(argv, check=True)
    assert failed.value.result.exit_code == 7 and failed.value.result.stdout == result.stdout
    with pytest.raises(OSLibError, match="launch"):
        run_capture(["nonexistent-whisp-095-executable"])
    with pytest.raises(ProcessTimeout) as timeout:
        run_capture([sys.executable, "-c", "import os,time;print(os.getpid(),flush=True);time.sleep(10)"],
                    timeout_s=0.5)
    pid = int(timeout.value.stdout.strip())
    assert not psutil.pid_exists(pid), "timed-out direct child was not reaped"


def test_real_wh_cli_app_calls_flags_and_subprocess_library():
    source = """
pyimport sys
pyimport whisper_lang.stdlib.os_lib as oslib
fn main():
    let parsed = oslib.parse_flags(["--count", "3"], [oslib.Flag("count", "int")])
    let captured = oslib.run_capture([sys.executable, "-c", "print(6 * 7)"])
    return captured.stdout_text().strip() + ":" + str(parsed.values["count"])
"""
    assert execute_wh_with_pyimport(source) == "42:3"
    print("real .wh CLI app: 42:3")


def test_invalid_command_and_schema_inputs_never_execute(tmp_path):
    for argv in (None, "echo unsafe", [], ["bad\0executable"], [3]):
        with pytest.raises(OSLibError):
            run_capture(argv)
    for timeout in (0, -1, True, float("inf")):
        with pytest.raises(OSLibError):
            run_capture([sys.executable, "-c", "print('must not run')"], timeout_s=timeout)
    with pytest.raises(OSLibError):
        run_capture([sys.executable], env={"BAD=NAME": "value"})
    with pytest.raises(FlagParseError):
        Flag("count", "int", default=True)
    with pytest.raises(FlagParseError):
        parse_flags(None, [])
    with pytest.raises(FlagParseError):
        parse_flags([], None)
    if os.name == "nt":
        with pytest.raises(OSLibError, match="batch"):
            run_capture(["example.cmd"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
