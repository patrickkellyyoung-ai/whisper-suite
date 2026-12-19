"""WHISP-574 safe allowlisted command runner acceptance tests."""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.registry import DEFAULT_STDLIB
from whisper_lang.stdlib.shell_lib import (
    CommandDenied, ShellError, ShellPolicy, parse_command, run_command,
)


def _policy(code: str, *, cwd_roots=(), allowed_environment=frozenset()):
    return ShellPolicy(
        commands={sys.executable: [("-c", code)]},
        cwd_roots=cwd_roots,
        allowed_environment=allowed_environment,
    )


def test_allowlisted_command_runs_directly_and_captures_real_output():
    code = "print('allowlist execution verified')"
    policy = _policy(code)
    result = run_command([sys.executable, "-c", code], policy=policy)
    assert result.ok and not result.timed_out
    assert result.stdout.strip() == "allowlist execution verified"
    assert result.returncode == 0 and result.argv[0] == sys.executable
    assert result.duration >= 0 and not result.output_truncated


@pytest.mark.parametrize("dialect", ["bash", "powershell", "cmd"])
def test_dialect_quoting_is_tokenized_without_shell_execution(dialect):
    code = "print('safe')"
    command = f'{shlex.quote(sys.executable)} -c "{code}"' if dialect != "cmd" else f'"{sys.executable}" -c "{code}"'
    policy = _policy(code)
    result = run_command(command, policy=policy, dialect=dialect)
    assert result.ok and result.stdout.strip() == "safe"
    assert parse_command(command, dialect=dialect) == [sys.executable, "-c", code]


@pytest.mark.parametrize("command", [
    "python -c print(1); whoami", "python -c print(1) | whoami",
    "python -c print(1) > out.txt", "python $HOME/run.py", "python\nwhoami",
])
def test_shell_operators_expansion_and_multiline_are_rejected(command):
    with pytest.raises(CommandDenied):
        parse_command(command, dialect="bash")


def test_unknown_executable_and_unapproved_arguments_are_denied():
    code = "print('approved')"
    policy = _policy(code)
    with pytest.raises(CommandDenied, match="not allowlisted"):
        run_command(["definitely-not-an-allowlisted-command"], policy=policy)
    with pytest.raises(CommandDenied, match="arguments"):
        run_command([sys.executable, "-c", "print('different')"], policy=policy)
    with pytest.raises(CommandDenied, match="arguments"):
        run_command([sys.executable, "-c", code, "extra"], policy=policy)


def test_timeout_and_output_are_bounded():
    slow = "import time; time.sleep(0.5)"
    result = run_command([sys.executable, "-c", slow], policy=_policy(slow), timeout=0.05)
    assert result.timed_out and not result.ok
    loud = "print('x' * 1000)"
    clipped = run_command([sys.executable, "-c", loud], policy=_policy(loud), output_limit=64)
    assert clipped.ok and clipped.output_truncated
    assert len(clipped.stdout.encode("utf-8")) == 64


def test_cwd_and_environment_require_separate_allowlists():
    code = "import os; print(os.getenv('WHISP_SAFE_VALUE', 'missing'))"
    policy = _policy(code, cwd_roots=[ROOT / "tests"], allowed_environment={"WHISP_SAFE_VALUE"})
    with pytest.raises(CommandDenied, match="outside allowed roots"):
        run_command([sys.executable, "-c", code], policy=policy, cwd=ROOT)
    with pytest.raises(CommandDenied, match="not allowlisted"):
        run_command([sys.executable, "-c", code], policy=policy, env={"PATH": "unsafe"})
    ok = run_command(
        [sys.executable, "-c", code], policy=policy, cwd=ROOT / "tests",
        env={"WHISP_SAFE_VALUE": "approved"},
    )
    assert ok.ok and ok.stdout.strip() == "approved"


def test_invalid_policy_limits_and_stdlib_registration():
    with pytest.raises(ShellError, match="PATH"):
        ShellPolicy(commands={"python": [()]}, allowed_environment=frozenset({"PATH"}))
    with pytest.raises(ShellError, match="timeout"):
        run_command([sys.executable], policy=ShellPolicy(commands={sys.executable: [()]}), timeout=0)
    module = DEFAULT_STDLIB.load_module("shell")
    assert module.ShellPolicy is ShellPolicy
    assert module.run_command is run_command


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_574_SHELL_LIB_TESTS_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
