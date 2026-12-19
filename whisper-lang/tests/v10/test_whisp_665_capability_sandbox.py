"""WHISP-665 acceptance: Deno-style capability sandbox.

Run: python tests/v10/test_whisp_665_capability_sandbox.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.capability_sandbox import (  # noqa: E402
    CapabilityError, PermissionDenied, Sandbox, SandboxedRuntime,
)


def denied(fn):
    try:
        fn()
    except PermissionDenied:
        return True
    return False


def test_default_denies_everything():
    s = Sandbox()
    assert denied(lambda: s.check_fs_read("/tmp/x"))
    assert denied(lambda: s.check_fs_write("/tmp/x"))
    assert denied(lambda: s.check_net("example.com", 443))
    assert denied(lambda: s.check_run(["ls"]))
    assert denied(lambda: s.check_env("HOME"))
    assert len(s.denied_attempts()) == 5


def test_allow_all_blanket_flags():
    s = Sandbox.from_flags(["--allow-fs", "--allow-net", "--allow-run", "--allow-env"])
    s.check_fs_read("/anywhere/at/all.txt")
    s.check_fs_write("/anywhere/at/all.txt")
    s.check_net("anything.example", 9999)
    s.check_run(["whatever", "--flag"])
    s.check_env("ANYTHING")
    assert s.denied_attempts() == []


def test_scoped_fs_read_write_split():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "data").mkdir()
        (root / "data" / "ok.txt").write_text("hi", encoding="utf-8")
        s = Sandbox.from_flags([f"--allow-read={root / 'data'}",
                                f"--allow-write={root / 'out'}"])
        rt = SandboxedRuntime(s)
        assert rt.read_text(root / "data" / "ok.txt") == "hi"
        assert denied(lambda: rt.read_text(root / "secret.txt"))
        assert denied(lambda: rt.write_text(root / "data" / "x.txt", "no"))
        written = rt.write_text(root / "out" / "made.txt", "yes")
        assert written.read_text(encoding="utf-8") == "yes"
        # path traversal out of the granted root is still denied
        assert denied(lambda: rt.read_text(root / "data" / ".." / "secret.txt"))


def test_net_host_port_wildcard_localhost():
    s = Sandbox.from_flags(["--allow-net=api.example.com:443,*.cdn.example.com,localhost:8080"])
    s.check_net("api.example.com", 443)
    assert denied(lambda: s.check_net("api.example.com", 80))
    assert denied(lambda: s.check_net("example.com", 443))       # bare domain != wildcard sub
    s.check_net("img.cdn.example.com", 443)
    s.check_net("a.b.cdn.example.com")
    s.check_net("127.0.0.1", 8080)                                # localhost alias
    assert denied(lambda: s.check_net("127.0.0.1", 9090))
    assert denied(lambda: s.check_net("evil.com", 443))


def test_run_allowlist_by_name_and_path():
    s = Sandbox.from_flags(["--allow-run=git,python3"])
    s.check_run(["git", "status"])
    # path-form invocations do NOT match bare-name grants (cwd-trojan guard)
    assert denied(lambda: s.check_run(["/usr/bin/git", "status"]))
    assert denied(lambda: s.check_run(["./git", "status"]))
    s2 = Sandbox.from_flags(["--allow-run=/usr/bin/git"])
    s2.check_run(["/usr/bin/git", "status"])    # exact path grant matches
    assert denied(lambda: s2.check_run(["git", "status"]))
    assert denied(lambda: s.check_run(["rm", "-rf", "/"]))
    assert denied(lambda: s.check_run(["python", "-c", "x"]))  # exact name only


def test_env_allowlist():
    s = Sandbox.from_flags(["--allow-env=HOME,PATH"])
    s.check_env("HOME")
    assert denied(lambda: s.check_env("AWS_SECRET_ACCESS_KEY"))
    rt = SandboxedRuntime(s)
    assert rt.env_get("HOME") == os.environ.get("HOME")
    assert denied(lambda: rt.env_get("SECRET"))


def test_deny_overrides_allow():
    s = Sandbox.from_flags(["--allow-fs", "--deny-write=/tmp/protected",
                            "--allow-net", "--deny-net=evil.com",
                            "--allow-env=HOME,SECRET", "--deny-env=SECRET"])
    assert denied(lambda: s.check_fs_write("/tmp/protected/x.txt"))
    s.check_fs_write("/tmp/other/x.txt")
    assert denied(lambda: s.check_net("evil.com", 443))
    s.check_net("good.com", 443)
    assert denied(lambda: s.check_env("SECRET"))
    s.check_env("HOME")


def test_runtime_run_real_subprocess():
    exe = sys.executable
    s = Sandbox.from_flags([f"--allow-run={exe}"])
    rt = SandboxedRuntime(s)
    proc = rt.run([exe, "-c", "print('sandboxed-hello')"])
    assert proc.returncode == 0 and "sandboxed-hello" in proc.stdout
    s2 = Sandbox.from_flags(["--allow-run=definitely-not-a-real-cmd-xyz"])
    rt2 = SandboxedRuntime(s2)
    assert denied(lambda: rt2.run([exe, "-c", "print(1)"]))


def test_flag_parsing_and_roundtrip():
    s = Sandbox.from_flags(["--allow-fs=/data,/logs", "--allow-net=example.com:443",
                            "--allow-env=HOME"])
    flags = s.to_flags()
    assert "--allow-fs=/data,/logs" in flags
    assert "--allow-net=example.com:443" in flags
    assert "--allow-env=HOME" in flags
    again = Sandbox.from_flags(flags)
    assert again.fs_read == s.fs_read and again.fs_write == s.fs_write
    assert again.net == s.net and again.env == s.env
    # blanket read then scoped write stay independent
    s2 = Sandbox.from_flags(["--allow-read", "--allow-write=/tmp/w"])
    assert s2.fs_read is True and s2.fs_write == ("/tmp/w",)


def test_unknown_and_malformed_flags():
    for bad in (["--allow-everything"], ["--allow-fs="], ["-A"], ["positional"]):
        try:
            Sandbox.from_flags(bad)
        except CapabilityError:
            pass
        else:
            raise AssertionError(f"expected CapabilityError for {bad}")


def test_audit_log_records_decisions():
    s = Sandbox.from_flags(["--allow-env=HOME"])
    s.check_env("HOME")
    assert denied(lambda: s.check_env("TOKEN"))
    log = s.audit_log()
    assert [(d.kind, d.allowed) for d in log] == [("env", True), ("env", False)]
    assert log[1].detail == "TOKEN" and log[1].reason


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-665 PASS: capability sandbox ({len(tests)} tests) - deny-by-default grants")
    print("WHISP665_CAPABILITY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
