"""WHISP-664 acceptance: monorepo workspace support.

Run: python tests/v10/test_whisp_664_workspaces.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.workspaces import (  # noqa: E402
    WorkspaceError, load_workspace, verify_workspace_lock, write_workspace_lock,
)


def manifest(name, version="0.1.0", deps=None):
    text = (f'[package]\nname = "{name}"\nversion = "{version}"\n'
            f'entry = "main.wh"\n')
    if deps:
        text += "\n[dependencies]\n" + "".join(
            f'{d} = "{v}"\n' for d, v in deps.items())
    return text


def make_ws(base: Path, root_extra="", members=("crates/a", "crates/b", "crates/c")):
    mem = ", ".join(f'"{m}"' for m in members)
    (base / "whisper.toml").write_text(
        f"[workspace]\nmembers = [{mem}]\n{root_extra}", encoding="utf-8")
    (base / "crates" / "a").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "a" / "whisper.toml").write_text(
        manifest("alpha"), encoding="utf-8")
    (base / "crates" / "b").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "b" / "whisper.toml").write_text(
        manifest("beta", deps={"alpha": "^0.1.0"}), encoding="utf-8")
    (base / "crates" / "c").mkdir(parents=True, exist_ok=True)
    (base / "crates" / "c" / "whisper.toml").write_text(
        manifest("gamma", deps={"beta": "^0.1.0", "alpha": "^0.1.0",
                                "external-lib": "^1.0.0"}), encoding="utf-8")


def test_load_glob_and_literal_members():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base, members=("crates/*",))
        ws = load_workspace(base)
        assert ws.member_names() == ["alpha", "beta", "gamma"]
        assert ws.find_member("beta").rel_path == "crates/b"
        assert ws.find_member("ghost") is None


def test_build_order_topological():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base)
        ws = load_workspace(base)
        order = [m.name for m in ws.build_order()]
        assert order == ["alpha", "beta", "gamma"], order


def test_exclude_pattern():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base, root_extra='exclude = ["crates/c"]\n',
                members=("crates/*",))
        ws = load_workspace(base)
        assert ws.member_names() == ["alpha", "beta"]


def test_root_package_member_dot():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "whisper.toml").write_text(
            manifest("rootpkg") + '\n[workspace]\nmembers = [".", "crates/a"]\n',
            encoding="utf-8")
        (base / "crates" / "a").mkdir(parents=True)
        (base / "crates" / "a" / "whisper.toml").write_text(
            manifest("alpha", deps={"rootpkg": "^0.1.0"}), encoding="utf-8")
        ws = load_workspace(base)
        assert ws.root_manifest is not None and ws.root_manifest.name == "rootpkg"
        assert ws.member_names() == ["alpha", "rootpkg"]
        assert [m.name for m in ws.build_order()] == ["rootpkg", "alpha"]


def test_missing_member_and_manifest_errors():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base, members=("crates/a", "crates/ghost"))
        try:
            load_workspace(base)
        except WorkspaceError as e:
            assert "ghost" in str(e)
        else:
            raise AssertionError("expected WorkspaceError for missing member dir")
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base)
        (base / "crates" / "b" / "whisper.toml").unlink()
        try:
            load_workspace(base)
        except WorkspaceError as e:
            assert "crates/b" in str(e)
        else:
            raise AssertionError("expected WorkspaceError for missing manifest")


def test_duplicate_member_names_rejected():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base)
        (base / "crates" / "d").mkdir(parents=True)
        (base / "crates" / "d" / "whisper.toml").write_text(
            manifest("alpha"), encoding="utf-8")  # same name as crates/a
        (base / "whisper.toml").write_text(
            '[workspace]\nmembers = ["crates/*"]\n', encoding="utf-8")
        try:
            load_workspace(base)
        except WorkspaceError as e:
            assert "duplicate" in str(e)
        else:
            raise AssertionError("expected duplicate-name WorkspaceError")


def test_cycle_detection():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base)
        (base / "crates" / "a" / "whisper.toml").write_text(
            manifest("alpha", deps={"gamma": "^0.1.0"}), encoding="utf-8")
        ws = load_workspace(base)
        try:
            ws.build_order()
        except WorkspaceError as e:
            assert "cycle" in str(e) and "alpha" in str(e), e
        else:
            raise AssertionError("expected cycle WorkspaceError")


def test_lockfile_write_and_verify():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base)
        ws = load_workspace(base)
        lock = Path(td) / "workspace.lock.json"
        write_workspace_lock(ws, lock)
        assert verify_workspace_lock(ws, lock) == []
        # deterministic: rewritten lock is byte-identical
        first = lock.read_bytes()
        write_workspace_lock(ws, lock)
        assert lock.read_bytes() == first
        # drift: bump beta's version in its manifest
        (base / "crates" / "b" / "whisper.toml").write_text(
            manifest("beta", version="0.2.0", deps={"alpha": "^0.1.0"}),
            encoding="utf-8")
        ws2 = load_workspace(base)
        problems = verify_workspace_lock(ws2, lock)
        assert problems and any("beta" in p for p in problems), problems


def test_no_workspace_table_and_missing_root():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "whisper.toml").write_text(manifest("solo"), encoding="utf-8")
        try:
            load_workspace(base)
        except WorkspaceError as e:
            assert "[workspace]" in str(e)
        else:
            raise AssertionError("expected WorkspaceError without [workspace]")
        try:
            load_workspace(Path(td) / "nowhere")
        except WorkspaceError:
            pass
        else:
            raise AssertionError("expected WorkspaceError for missing root")


def test_nested_workspace_rejected():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        make_ws(base)
        (base / "crates" / "a" / "whisper.toml").write_text(
            manifest("alpha") + '\n[workspace]\nmembers = ["."]\n',
            encoding="utf-8")
        try:
            load_workspace(base)
        except WorkspaceError as e:
            assert "nested" in str(e)
        else:
            raise AssertionError("expected nested-workspace WorkspaceError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-664 PASS: workspaces ({len(tests)} tests) - members, build order, lockfile")
    print("WHISP664_WORKSPACES_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
