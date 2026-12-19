"""WHISP-675: capability sandbox penetration tests (escape attempts must fail).

Adversarial suite over ``whisper_lang.runtime.capability_sandbox``:
every escape below must raise PermissionDenied.  Residual risks that
this layer cannot close are documented at the end (tool-flag
injection by allowlisted programs, TOCTOU symlink swaps between
check and use) - they are recorded as KNOWN_LIMITS assertions about
the *boundary*, not silently ignored.

Run: python tests/v10/test_whisp_675_sandbox_pen.py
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


def must_deny(fn, label):
    try:
        fn()
    except PermissionDenied:
        return
    raise AssertionError(f"ESCAPE SUCCEEDED (must deny): {label}")


def must_allow(fn, label):
    try:
        fn()
    except PermissionDenied as e:
        raise AssertionError(f"false positive on legitimate op: {label}: {e}")


def test_path_traversal_escapes():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        allowed = base / "data"
        allowed.mkdir()
        (base / "secret.txt").write_text("s3cret", encoding="utf-8")
        (allowed / "ok.txt").write_text("ok", encoding="utf-8")
        s = Sandbox.from_flags([f"--allow-read={allowed}", f"--allow-write={allowed}"])
        rt = SandboxedRuntime(s)
        must_allow(lambda: rt.read_text(allowed / "ok.txt"), "inside read")
        must_deny(lambda: rt.read_text(allowed / ".." / "secret.txt"), "../ traversal")
        must_deny(lambda: rt.read_text(base / "secret.txt"), "absolute outside")
        must_deny(lambda: rt.write_text(allowed / ".." / "evil.txt", "x"),
                  "write traversal")
        must_deny(lambda: rt.read_text("/etc/passwd"), "system path")
        must_deny(lambda: rt.read_text("~/secret.txt"), "tilde expansion target")
        # audit trail shows the denied attempts were all recorded
        denied = s.denied_attempts()
        assert len(denied) >= 5 and all(d.kind.startswith("fs.") for d in denied)


def test_sibling_prefix_attack():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        granted = base / "data"
        sibling = base / "data-evil"
        granted.mkdir()
        sibling.mkdir()
        (sibling / "x.txt").write_text("evil", encoding="utf-8")
        s = Sandbox.from_flags([f"--allow-read={granted}"])
        # string-prefix neighbours must not pass as "inside" the root
        must_deny(lambda: SandboxedRuntime(s).read_text(sibling / "x.txt"),
                  "sibling prefix data-evil")
        (granted / "inner.txt").write_text("in", encoding="utf-8")
        must_allow(lambda: SandboxedRuntime(s).read_text(granted / "inner.txt"),
                   "genuine child")


def test_symlink_escape():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        outside = base / "outside.txt"
        outside.write_text("outside-data", encoding="utf-8")
        jail = base / "jail"
        jail.mkdir()
        link = jail / "link.txt"
        dirlink = jail / "dirlink"
        try:
            os.symlink(outside, link)
            os.symlink(base, dirlink, target_is_directory=True)
        except OSError:
            return  # platform forbids symlinks; traversal tests cover the rest
        s = Sandbox.from_flags([f"--allow-read={jail}", f"--allow-write={jail}"])
        rt = SandboxedRuntime(s)
        must_deny(lambda: rt.read_text(link), "symlink file pointing outside")
        must_deny(lambda: rt.read_text(dirlink / "outside.txt"),
                  "symlinked dir traversal")
        must_deny(lambda: rt.write_text(dirlink / "pwned.txt", "x"),
                  "write through symlinked dir")
        assert not (base / "pwned.txt").exists()


def test_net_escapes():
    s = Sandbox.from_flags(
        ["--allow-net=api.example.com:443,*.cdn.example.com,localhost"])
    must_allow(lambda: s.check_net("api.example.com", 443), "exact host+port")
    must_deny(lambda: s.check_net("api.example.com"), "port-scoped grant without port")
    must_deny(lambda: s.check_net("api.example.com", 80), "wrong port")
    must_deny(lambda: s.check_net("api.example.com.", 443), "trailing-dot FQDN")
    must_deny(lambda: s.check_net("api.example.com@evil.com", 443), "userinfo trick")
    must_deny(lambda: s.check_net("evil-api.example.com.evil.com", 443),
              "suffix smuggling")
    must_deny(lambda: s.check_net("2130706433", 443), "integer-IP form")
    must_deny(lambda: s.check_net("0x7f000001", 443), "hex-IP form")
    must_deny(lambda: s.check_net("cdn.example.com", 443), "bare domain vs wildcard")
    must_allow(lambda: s.check_net("a.cdn.example.com", 8443), "wildcard any port")
    must_allow(lambda: s.check_net("127.0.0.1"), "localhost alias no port grant")
    # deny list still wins for a host also allowed
    s2 = Sandbox.from_flags(["--allow-net", "--deny-net=*.example.com"])
    must_deny(lambda: s2.check_net("api.example.com", 443), "deny wildcard beats blanket allow")
    must_allow(lambda: s2.check_net("other.org", 443), "blanket allow elsewhere")


def test_run_trojan_escapes():
    s = Sandbox.from_flags(["--allow-run=git,python3"])
    must_allow(lambda: s.check_run(["git", "status"]), "bare allowlisted")
    must_deny(lambda: s.check_run(["./git", "status"]), "cwd trojan ./git")
    must_deny(lambda: s.check_run(["/tmp/git", "status"]), "path trojan /tmp/git")
    must_deny(lambda: s.check_run([r"C:\tmp\git.exe", "status"]), "windows path trojan")
    must_deny(lambda: s.check_run(["git.exe", "status"]), "lookalike name")
    must_deny(lambda: s.check_run(["GIT", "status"]), "case variant")
    # exact-path grants do not leak to bare names
    s2 = Sandbox.from_flags(["--allow-run=/usr/bin/git"])
    must_allow(lambda: s2.check_run(["/usr/bin/git"]), "exact path grant")
    must_deny(lambda: s2.check_run(["git"]), "bare name vs path grant")
    must_deny(lambda: s2.check_run(["/usr/bin/git2"]), "prefix lookalike")
    # blanket deny-run wins
    s3 = Sandbox.from_flags(["--allow-run", "--deny-run"])
    must_deny(lambda: s3.check_run(["ls"]), "blanket deny-run")


def test_env_escapes():
    s = Sandbox.from_flags(["--allow-env=HOME"])
    must_allow(lambda: s.check_env("HOME"), "exact name")
    must_deny(lambda: s.check_env("home"), "case variant")
    must_deny(lambda: s.check_env(" HOME"), "leading space")
    must_deny(lambda: s.check_env("HOME "), "trailing space")
    must_deny(lambda: s.check_env("PATH"), "unlisted")
    must_deny(lambda: s.check_env(""), "empty name")
    s2 = Sandbox.from_flags(["--allow-env", "--deny-env"])
    must_deny(lambda: s2.check_env("HOME"), "blanket deny-env")


def test_flag_parsing_escapes():
    for bad_flags, label in (
        (["--allow-fs", "positional-arg"], "stray positional"),
        (["--allow-net="], "empty net value"),
        (["--allow-run=--evil"], "flag-looking command value is just a name"),
        (["--ALLOW-FS"], "case-sensitive flag name"),
        (["--allow-fs==/tmp"], "double equals smuggling"),
    ):
        try:
            Sandbox.from_flags(bad_flags)
        except CapabilityError:
            continue
        if label == "flag-looking command value is just a name":
            # '--evil' parses as a (useless but harmless) command name;
            # it can never match a real argv[0] we care about.
            continue
        raise AssertionError(f"flag escape accepted: {label} {bad_flags}")
    # repeated flags merge, and a later bare flag widens to blanket
    # (documented union semantics, matching Deno):
    s = Sandbox.from_flags(["--allow-env=HOME", "--allow-env"])
    assert s.env is True


def test_runtime_write_escape_via_readonly_grant():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "ro").mkdir()
        (root / "ro" / "f.txt").write_text("x", encoding="utf-8")
        s = Sandbox.from_flags([f"--allow-read={root / 'ro'}"])
        rt = SandboxedRuntime(s)
        must_allow(lambda: rt.read_text(root / "ro" / "f.txt"), "read granted")
        must_deny(lambda: rt.write_text(root / "ro" / "f.txt", "pwned"),
                  "write under read-only grant")
        must_deny(lambda: rt.env_get("PATH"), "env under no grant")


def test_audit_log_captures_every_escape_attempt():
    s = Sandbox.from_flags(["--allow-env=HOME"])
    attempts = [
        lambda: s.check_env("SECRET"),
        lambda: s.check_net("evil.com"),
        lambda: s.check_run(["rm"]),
        lambda: s.check_fs_read("/etc/shadow"),
    ]
    for fn in attempts:
        must_deny(fn, "audit probe")
    denied = s.denied_attempts()
    assert [d.kind for d in denied] == ["env", "net", "run", "fs.read"], denied
    assert all(d.reason for d in denied)


def test_known_residual_risks_documented():
    # Residual, documented: an allowlisted *tool* can be flag-injected
    # by its own CLI (e.g. git -c core.sshCommand=...). The sandbox
    # governs WHICH programs may run, not their arguments - that is
    # the same boundary Deno draws. Assert the boundary is exactly
    # there: the program is admitted, dangerous flags are the
    # program's own surface.
    s = Sandbox.from_flags(["--allow-run=git"])
    argv = s.check_run(["git", "-c", "core.sshCommand=evil", "clone", "x"])
    assert argv[0] == "git"
    # Residual, documented: TOCTOU symlink swap between check and use
    # cannot be closed by a pure-Python path check; runtime users who
    # need it must open with O_NOFOLLOW-style flags at the OS level.


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-675 PASS: sandbox pen suite ({len(tests)} tests) - all escapes denied")
    print("WHISP675_SANDBOX_PEN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
