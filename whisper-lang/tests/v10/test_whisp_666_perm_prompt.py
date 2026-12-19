"""Real sandbox operations after explicit approvals; deny precedence is retained."""
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.runtime.capability_sandbox import CapabilityError, PermissionDenied, Sandbox, SandboxedRuntime
from whisper_lang.runtime.perm_prompt import ApprovalError, PermissionPrompter


def test_real_owned_file_read_and_write_require_separate_approvals(tmp_path):
    path = tmp_path / "owned.txt"
    path.write_text("before")
    sandbox = Sandbox()
    seen = []
    def approve(request):
        seen.append(request)
        return True
    prompter = PermissionPrompter(sandbox, approve)
    runtime = SandboxedRuntime(sandbox)
    with pytest.raises(PermissionDenied):
        runtime.read_text(path)
    assert prompter.require_read(path) == path
    assert runtime.read_text(path) == "before"
    prompter.require_read(path)
    assert len(seen) == 1
    with pytest.raises(PermissionDenied):
        runtime.write_text(path, "not approved")
    prompter.require_write(path)
    runtime.write_text(path, "actual approved write")
    assert path.read_text() == "actual approved write"
    assert [request.kind for request in seen] == ["fs.read", "fs.write"]
    with pytest.raises(PermissionDenied):
        runtime.read_text(tmp_path / "other.txt")


def test_denials_never_prompt_and_denial_added_during_approval_wins(tmp_path):
    path = tmp_path / "blocked.txt"
    sandbox = Sandbox.from_flags([f"--deny-read={path}"])
    seen = []
    prompter = PermissionPrompter(sandbox, lambda request: seen.append(request))
    with pytest.raises(PermissionDenied):
        prompter.require_read(path)
    assert seen == [] and sandbox.fs_read is None
    sandbox = Sandbox()
    def deny_during_prompt(_):
        sandbox.deny_env = ("BLOCKED",)
        return True
    with pytest.raises(PermissionDenied):
        PermissionPrompter(sandbox, deny_during_prompt).require_env("BLOCKED")
    assert sandbox.env is None


def test_exact_env_command_and_port_scopes_execute_real_process(monkeypatch):
    sandbox = Sandbox()
    prompter = PermissionPrompter(sandbox, lambda _: True)
    monkeypatch.setenv("WHISPER_PROMPT_TEST", "actual value")
    prompter.require_env("WHISPER_PROMPT_TEST")
    assert SandboxedRuntime(sandbox).env_get("WHISPER_PROMPT_TEST") == "actual value"
    with pytest.raises(PermissionDenied):
        sandbox.check_env("OTHER")
    command = [sys.executable, "-c", "print('approved process')"]
    assert prompter.require_run(command) == command
    result = SandboxedRuntime(sandbox).run(command, check=True, timeout=5)
    assert result.stdout.strip() == "approved process"
    prompter.require_net("127.0.0.1", 443)
    sandbox.check_net("127.0.0.1", 443)
    with pytest.raises(PermissionDenied):
        sandbox.check_net("127.0.0.1", 80)


def test_bad_approval_and_noninteractive_cli_cannot_grant(tmp_path):
    for decision in (False, "allow", 1):
        sandbox = Sandbox()
        with pytest.raises(ApprovalError):
            PermissionPrompter(sandbox, lambda _: decision).require_read(tmp_path / "x")
        assert sandbox.fs_read is None
    with pytest.raises(CapabilityError):
        PermissionPrompter(Sandbox()).require_net("*", 443)
    run = subprocess.run([sys.executable, "-m", "whisper_lang.runtime.perm_prompt", "read", str(tmp_path)],
                         cwd=ROOT, input="allow\n", capture_output=True, text=True, timeout=5)
    assert run.returncode == 1 and "interactive terminal" in run.stderr


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-666 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
