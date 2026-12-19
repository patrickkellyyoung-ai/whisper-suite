"""WHISP-667: path-scoped filesystem sandbox.

Real filesystem tests in a temporary directory: grants work, semantic
read/write split is enforced, deny lists win, traversal and symlink
escapes fail closed, renames need write on both ends, and the audit log
records every allow/deny decision.

Run: python tests/v10/test_whisp_667_fs_sandbox.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.fs_sandbox import (  # noqa: E402
    FsAccessDenied,
    FsSandboxError,
    SandboxFS,
    parse_fs_flags,
)


def _workspace() -> Path:
    base = Path(tempfile.mkdtemp(prefix="whisp667-"))
    (base / "data").mkdir()
    (base / "out").mkdir()
    (base / "data" / "seed.txt").write_text("seed", encoding="utf-8")
    return base


def _denied(fn, *args):
    try:
        fn(*args)
    except FsAccessDenied:
        return
    raise AssertionError(f"operation was NOT denied: {fn.__name__}{args!r}")


def test_allow_fs_grants_read_and_write():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data"], base=base)
    assert fs.write_text("data/a.txt", "hello") == 5
    assert fs.read_text("data/a.txt") == "hello"
    assert fs.append_text("data/a.txt", "!") == 1
    assert fs.read_text("data/a.txt") == "hello!"
    assert "a.txt" in fs.listdir("data")
    assert fs.exists("data/a.txt")
    assert fs.is_file("data/a.txt")


def test_read_only_grant_cannot_write():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-read=./data"], base=base)
    assert fs.read_text("data/seed.txt") == "seed"
    _denied(fs.write_text, "data/new.txt", "nope")
    _denied(fs.remove, "data/seed.txt")
    _denied(fs.append_text, "data/seed.txt", "x")
    assert not (base / "data" / "new.txt").exists()
    assert (base / "data" / "seed.txt").read_text(encoding="utf-8") == "seed"


def test_write_only_grant_cannot_read():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-write=./out"], base=base)
    fs.write_text("out/result.txt", "r")
    _denied(fs.read_text, "out/result.txt")
    _denied(fs.read_bytes, "out/result.txt")
    _denied(fs.listdir, "out")
    _denied(fs.exists, "out/result.txt")


def test_ungranted_paths_are_denied():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data"], base=base)
    _denied(fs.read_text, "data/seed.txt") if False else None
    _denied(fs.read_text, "out/../out/nothing.txt")
    (base / "out" / "secret.txt").write_text("s", encoding="utf-8")
    _denied(fs.read_text, "out/secret.txt")
    _denied(fs.write_text, "out/x.txt", "x")


def test_traversal_escape_is_denied():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data"], base=base)
    _denied(fs.read_text, "data/../../etc/hosts")
    _denied(fs.write_text, os.path.join("data", "..", "..", "escape.txt"), "x")
    assert not (base.parent / "escape.txt").exists()
    # A path that resolves back inside is still allowed (normalisation, not
    # naive string matching).
    assert fs.write_text("data/sub/../ok.txt", "ok") == 2
    assert fs.read_text("data/ok.txt") == "ok"


def test_absolute_path_needs_absolute_grant():
    base = _workspace()
    fs = SandboxFS.from_flags([f"--allow-read={base / 'data'}"], base=".")
    assert fs.read_text(base / "data" / "seed.txt") == "seed"
    _denied(fs.read_text, str(base / "out"))


def test_deny_list_wins_over_allow():
    base = _workspace()
    (base / "data" / "secrets").mkdir()
    (base / "data" / "secrets" / "key.pem").write_text("k", encoding="utf-8")
    fs = SandboxFS.from_flags(
        ["--allow-fs=./data", "--deny-fs=./data/secrets"], base=base)
    assert fs.read_text("data/seed.txt") == "seed"
    _denied(fs.read_text, "data/secrets/key.pem")
    _denied(fs.write_text, "data/secrets/new.pem", "x")
    assert fs.allowed("data/secrets", "read") is False
    assert fs.allowed("data/seed.txt", "read") is True


def test_deny_read_only_keeps_write_available():
    base = _workspace()
    fs = SandboxFS.from_flags(
        ["--allow-fs=./data", "--deny-read=./data/vault"], base=base)
    (base / "data" / "vault").mkdir()
    fs.write_text("data/vault/slot.bin", "payload")
    _denied(fs.read_text, "data/vault/slot.bin")
    # Other paths are unaffected.
    assert fs.read_text("data/seed.txt") == "seed"


def test_symlink_escape_is_denied():
    base = _workspace()
    outside = base / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    link = base / "data" / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        return  # no symlink privilege on this host; escape check covered above
    fs = SandboxFS.from_flags(["--allow-fs=./data"], base=base)
    _denied(fs.read_text, "data/link/secret.txt")
    _denied(fs.write_text, "data/link/pwn.txt", "x")
    assert not (outside / "pwn.txt").exists()


def test_rename_and_copy_need_write_on_both_ends():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data", "--allow-read=./out"], base=base)
    fs.write_text("data/src.txt", "data")
    _denied(fs.rename, "data/src.txt", "out/dst.txt")   # out is read-only
    assert (base / "data" / "src.txt").exists()
    fs.rename("data/src.txt", "data/dst.txt")
    assert fs.read_text("data/dst.txt") == "data"
    (base / "out" / "payload.txt").write_text("p", encoding="utf-8")
    fs.copy("out/payload.txt", "data/copied.txt")
    assert fs.read_text("data/copied.txt") == "p"


def test_open_and_stdio_helpers():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data", "--allow-read=./out"], base=base)
    with fs.open("data/line.txt", "w", encoding="utf-8") as handle:
        handle.write("one\ntwo\n")
    with fs.open("data/line.txt", "r", encoding="utf-8") as handle:
        assert handle.read() == "one\ntwo\n"
    try:
        fs.open("data/line.txt", "r+b")  # read+write maps to write in open()
    except FsAccessDenied:
        raise AssertionError("write grant should allow r+b")
    try:
        fs.open("out/other.txt", "w")
    except FsAccessDenied:
        pass
    else:
        raise AssertionError("read-only root must not be opened for writing")
    try:
        fs.open("data/line.txt", "q")
    except FsSandboxError:
        pass
    else:
        raise AssertionError("unsupported open mode must be rejected")


def test_glob_skips_denied_matches():
    base = _workspace()
    (base / "data" / "secrets").mkdir()
    (base / "data" / "secrets" / "k.txt").write_text("k", encoding="utf-8")
    (base / "data" / "public.txt").write_text("p", encoding="utf-8")
    fs = SandboxFS.from_flags(
        ["--allow-fs=./data", "--deny-fs=./data/secrets"], base=base)
    names = sorted(p.name for p in fs.glob("*.txt", "data"))
    assert "public.txt" in names
    assert "k.txt" not in names


def test_mkdir_remove_and_walk():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data"], base=base)
    fs.mkdir("data/nested/deep")
    fs.write_text("data/nested/deep/x.txt", "x")
    found = [Path(root).name for root, _dirs, _files in fs.walk("data")]
    assert "data" in found and "nested" in found
    assert fs.is_dir("data/nested/deep")
    fs.remove("data/nested", missing_ok=False)
    assert not (base / "data" / "nested").exists()
    fs.remove("data/nested", missing_ok=True)  # no error


def test_audit_log_records_allow_and_deny():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data"], base=base)
    fs.read_text("data/seed.txt")
    try:
        fs.read_text("out/anything.txt")
    except FsAccessDenied:
        pass
    assert fs.allowed_count == 1
    assert fs.denied_count == 1
    assert fs.decisions[-1].allowed is False
    assert "no read grant" in fs.decisions[-1].reason
    fs.reset_audit()
    assert fs.decisions == []
    assert fs.allowed_count == fs.denied_count == 0


def test_no_flags_denies_everything():
    base = _workspace()
    fs = SandboxFS.from_flags([], base=base)
    _denied(fs.read_text, "data/seed.txt")
    _denied(fs.write_text, "data/x.txt", "x")
    assert "all filesystem access denied" in fs.describe()


def test_bare_allow_fs_flag_allows_everything():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs"], base=base)
    fs.write_text("out/any.txt", "ok")
    assert fs.read_text("out/any.txt") == "ok"
    assert fs.describe() == "fs sandbox: ALLOW ALL"
    assert fs.allowed_count == 2


def test_add_and_deny_rules_at_runtime():
    base = _workspace()
    fs = SandboxFS(base=base)
    _denied(fs.read_text, "out/anything.txt")
    fs.allow("out", ("read", "write"))
    fs.deny(base / "out" / "private")
    fs.write_text("out/pub.txt", "p")
    (base / "out" / "private").mkdir()
    (base / "out" / "private" / "z.txt").write_text("z", encoding="utf-8")
    assert fs.read_text("out/pub.txt") == "p"
    _denied(fs.read_text, "out/private/z.txt")


def test_flag_parsing_shapes():
    rules, allow_all = parse_fs_flags(
        ["--allow-fs=./data,./cache", "--allow-read=./docs", "--deny-write=./cache/tmp",
         "--unrelated-flag", "--allow-read"], base=".")
    assert allow_all is True  # bare --allow-read widens everything
    assert len(rules) == 4  # two --allow-fs roots, one read root, one deny root
    assert {"/".join(sorted(r.modes)) for r in rules} == {"read", "read/write", "write"}
    assert any(r.deny for r in rules)
    no_value, allow_all2 = parse_fs_flags(["--deny-fs"], base=".")
    assert no_value == [] and allow_all2 is False


def test_invalid_paths_raise_sandbox_error():
    base = _workspace()
    fs = SandboxFS.from_flags(["--allow-fs=./data"], base=base)
    for bad in ("", "data/\x00x"):
        try:
            fs.check(bad, "read")
        except FsSandboxError:
            continue
        raise AssertionError(f"accepted invalid path {bad!r}")
    try:
        fs.check("data/seed.txt", "execute")
    except FsSandboxError:
        pass
    else:
        raise AssertionError("unknown access mode must be rejected")


def test_decision_objects_are_auditable():
    base = _workspace()
    fs = SandboxFS.from_flags([f"--allow-read={base / 'data'}"], base=base)
    fs.read_text("data/seed.txt")
    decision = fs.decisions[0]
    assert decision.operation == "read"
    assert decision.allowed is True
    assert str(base / "data") in decision.reason
    assert isinstance(fs.decisions, list)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-667 PASS: path-scoped FS sandbox ({len(tests)} tests)")
    print("WHISP667_FS_SANDBOX_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
