"""WHISP-678: monorepo workspace end-to-end test.

Builds real on-disk workspaces (``whisper.toml`` roots + member manifests +
``.wh`` entry programs), loads them with
:mod:`whisper_lang.pkg.workspaces`, executes every member's entry through the
full runtime in dependency order, and exercises the deterministic workspace
lockfile end to end, including drift detection and every documented error path.

Everything here runs against real files and the real parser/runtime -- no
fixtures are faked and no assertion is vacuous.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.workspaces import (  # noqa: E402
    Workspace,
    WorkspaceError,
    load_workspace,
    verify_workspace_lock,
    write_workspace_lock,
)
from whisper_lang.pkg.workspace_runner import (  # noqa: E402
    WorkspacePackage,
    run_workspace,
    topological_order,
)
from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: E402

PASS_TOKEN = "WHISP-678 PASS"

ROOT_MANIFEST = (
    "[workspace]\n"
    'members = ["crates/*", "apps/cli"]\n'
    'exclude = ["crates/skipme"]\n'
)


def make_member(base: Path, rel: str, name: str, deps: str = "", value: int = 1) -> Path:
    """Create a real member package with a manifest and a runnable entry."""
    directory = base / rel
    directory.mkdir(parents=True, exist_ok=True)
    manifest = (
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nentry = "main.wh"\n'
        'kind = "console"\n'
    )
    if deps:
        manifest += "\n[dependencies]\n" + deps
    (directory / "whisper.toml").write_text(manifest, encoding="utf-8")
    (directory / "main.wh").write_text(
        f"fn value():\n    return {value}\n\nprint(\"{name}:{value}\")\n",
        encoding="utf-8",
    )
    return directory


def make_workspace(base: Path) -> Path:
    """core -> alpha -> beta -> app, plus an excluded member and a stray dir."""
    (base / "whisper.toml").write_text(ROOT_MANIFEST, encoding="utf-8")
    make_member(base, "crates/core", "core", value=10)
    make_member(base, "crates/alpha", "alpha", deps='core = "^0.1.0"\n', value=20)
    make_member(base, "crates/beta", "beta", deps='alpha = "^0.1.0"\n', value=30)
    make_member(base, "apps/cli", "app", deps='beta = "^0.1.0"\ncrate = "~1.0.0"\n', value=40)
    make_member(base, "crates/skipme", "skipme", value=99)
    return base


# --------------------------------------------------------------------------- #
# Loading real workspaces
# --------------------------------------------------------------------------- #


def test_load_workspace_from_disk_expands_globs_and_excludes(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    assert isinstance(ws, Workspace)
    assert ws.root == tmp_path.resolve()
    assert ws.member_names() == ["alpha", "app", "beta", "core"]
    assert [m.rel_path for m in ws.members] == [
        "crates/alpha",
        "crates/beta",
        "crates/core",
        "apps/cli",
    ]
    # The excluded member is not part of the workspace.
    assert ws.find_member("skipme") is None
    assert isinstance(ws.member_names(), list)
    # Member manifests are parsed, not just listed.
    assert ws.find_member("app").manifest.dependencies["crate"] == "~1.0.0"
    assert ws.find_member("app").manifest_sha256 == __import__("hashlib").sha256(
        (tmp_path / "apps" / "cli" / "whisper.toml").read_bytes()
    ).hexdigest()


def test_root_package_joins_and_is_parsed(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = [".", "libs/*"]\n\n'
        '[package]\nname = "rootpkg"\nversion = "1.2.3"\nentry = "main.wh"\n',
        encoding="utf-8",
    )
    (tmp_path / "main.wh").write_text('print("root")\n', encoding="utf-8")
    make_member(tmp_path, "libs/leaf", "leaf")
    ws = load_workspace(tmp_path)
    assert ws.root_manifest is not None
    assert ws.root_manifest.name == "rootpkg"
    assert ws.root_manifest.version == "1.2.3"
    assert [m.rel_path for m in ws.members] == [".", "libs/leaf"]
    assert ws.find_member("rootpkg") is not None


def test_build_order_is_dependency_first_and_deterministic(tmp_path: Path) -> None:
    make_workspace(tmp_path)
    ws = load_workspace(tmp_path)
    order = [m.name for m in ws.build_order()]
    assert order == ["core", "alpha", "beta", "app"]
    assert [m.name for m in ws.build_order()] == order  # stable across calls
    # External dependencies never become edges.
    assert "crate" not in order


def test_build_order_suppresses_shared_dependency(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["m/*"]\n', encoding="utf-8"
    )
    make_member(tmp_path, "m/dep", "dep")
    make_member(tmp_path, "m/one", "one", deps='dep = "^0.1.0"\n')
    make_member(tmp_path, "m/two", "two", deps='dep = "^0.1.0"\none = "^0.1.0"\n')
    ws = load_workspace(tmp_path)
    order = [m.name for m in ws.build_order()]
    assert order.index("dep") < order.index("one") < order.index("two")
    assert len(order) == len(set(order)) == 3


def test_dependency_cycle_is_rejected_with_the_cycle_named(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["m/*"]\n', encoding="utf-8"
    )
    make_member(tmp_path, "m/a", "a", deps='b = "^0.1.0"\n')
    make_member(tmp_path, "m/b", "b", deps='a = "^0.1.0"\n')
    ws = load_workspace(tmp_path)
    with pytest.raises(WorkspaceError) as excinfo:
        ws.build_order()
    message = str(excinfo.value)
    assert "cycle" in message
    assert "a -> b -> a" in message or "b -> a -> b" in message


# --------------------------------------------------------------------------- #
# Executing the workspace end to end
# --------------------------------------------------------------------------- #


def test_every_member_entry_runs_in_build_order(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    expected_values = {"core": 10, "alpha": 20, "beta": 30, "app": 40}
    executed: list[tuple[str, str]] = []
    for member in ws.build_order():
        entry = member.path / member.manifest.entry
        assert entry.is_file(), entry
        _ret, printed, globals_dict = run_whisper_program(
            entry.read_text(encoding="utf-8"),
            source_path=entry,
            call_main=False,
            capture_stdout=True,
        )
        expected = expected_values[member.name]
        assert printed == [f"{member.name}:{expected}"], printed
        assert globals_dict["value"]() == expected
        executed.append((member.name, printed[0]))
    assert [name for name, _ in executed] == ["core", "alpha", "beta", "app"]
    assert executed[-1] == ("app", "app:40")


def test_workspace_runner_matches_workspace_build_order(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    packages = [
        WorkspacePackage(
            name=m.name,
            deps=sorted(d for d in m.manifest.dependencies
                        if ws.find_member(d) is not None),
        )
        for m in ws.members
    ]
    runner_order = topological_order(packages)
    assert sorted(runner_order) == ws.member_names()
    assert runner_order.index("core") < runner_order.index("alpha")
    assert runner_order.index("alpha") < runner_order.index("beta")
    assert runner_order.index("beta") < runner_order.index("app")

    calls: list[str] = []

    def runner(name: str) -> bool:
        calls.append(name)
        entry = ws.find_member(name).path / "main.wh"
        _ret, printed, _globals = run_whisper_program(
            entry.read_text(encoding="utf-8"), source_path=entry,
            call_main=False, capture_stdout=True,
        )
        return bool(printed)

    results = run_workspace(packages, runner)
    assert calls == runner_order
    assert results == {name: True for name in runner_order}


def test_failing_member_does_not_stop_the_workspace_run(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    packages = [WorkspacePackage(name=m.name, deps=[]) for m in ws.members]
    seen: list[str] = []

    def runner(name: str) -> bool:
        seen.append(name)
        return name != "alpha"  # one member fails to build

    results = run_workspace(packages, runner)
    assert results["alpha"] is False
    assert all(results[name] is True for name in results if name != "alpha")
    assert sorted(seen) == ws.member_names()


# --------------------------------------------------------------------------- #
# Lockfile
# --------------------------------------------------------------------------- #


def test_lockfile_is_deterministic_and_verifies_clean(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    first = tmp_path / "build" / "ws.lock.json"
    second = tmp_path / "build" / "ws-copy.lock.json"
    assert write_workspace_lock(ws, first) == str(first)
    write_workspace_lock(ws, second)
    assert first.read_bytes() == second.read_bytes()
    assert verify_workspace_lock(ws, first) == []

    payload = json.loads(first.read_text(encoding="utf-8"))
    assert payload["format"] == "whisp-workspace-lock-v1"
    assert [entry["name"] for entry in payload["members"]] == [
        "core", "alpha", "beta", "app"
    ]
    app = payload["members"][-1]
    assert app["version"] == "0.1.0" and app["path"] == "apps/cli"
    assert app["dependencies"] == ["beta", "crate"]
    import hashlib

    assert app["manifest_sha256"] == hashlib.sha256(
        (tmp_path / "apps" / "cli" / "whisper.toml").read_bytes()
    ).hexdigest()


def test_lockfile_detects_manifest_edit(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    lock = tmp_path / "ws.lock.json"
    write_workspace_lock(ws, lock)
    manifest = tmp_path / "crates" / "alpha" / "whisper.toml"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("0.1.0", "0.2.0"),
                        encoding="utf-8")
    problems = verify_workspace_lock(load_workspace(tmp_path), lock)
    assert any("alpha" in p and "manifest changed" in p for p in problems)
    assert any("version drift" in p and "0.1.0" in p and "0.2.0" in p for p in problems)


def test_lockfile_detects_member_added_removed_and_moved(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    lock = tmp_path / "ws.lock.json"
    write_workspace_lock(ws, lock)

    make_member(tmp_path, "crates/gamma", "gamma")
    problems = verify_workspace_lock(load_workspace(tmp_path), lock)
    assert any("gamma" in p and "missing from lockfile" in p for p in problems)

    # Remove a member declared in the lock -> unknown member reported.
    import shutil

    shutil.rmtree(tmp_path / "crates" / "beta")
    problems = verify_workspace_lock(load_workspace(tmp_path), lock)
    assert any("beta" in p and "unknown member" in p for p in problems)

    # Move a member directory -> path drift reported.
    shutil.move(str(tmp_path / "crates" / "core"), str(tmp_path / "crates" / "core2"))
    problems = verify_workspace_lock(load_workspace(tmp_path), lock)
    assert any("core" in p and "path drift" in p for p in problems)


def test_lockfile_corruption_and_missing_are_reported(tmp_path: Path) -> None:
    ws = load_workspace(make_workspace(tmp_path))
    missing = tmp_path / "nope.lock.json"
    assert verify_workspace_lock(ws, missing) == [f"lockfile missing: {missing}"]

    broken = tmp_path / "broken.lock.json"
    broken.write_text("{not json", encoding="utf-8")
    assert any("unreadable" in p for p in verify_workspace_lock(ws, broken))

    wrong = tmp_path / "wrong.lock.json"
    wrong.write_text(json.dumps({"format": "other"}), encoding="utf-8")
    assert verify_workspace_lock(ws, wrong) == ["lockfile has wrong format marker"]

    empty = tmp_path / "empty.lock.json"
    empty.write_text(json.dumps({"format": "whisp-workspace-lock-v1", "members": []}),
                     encoding="utf-8")
    problems = verify_workspace_lock(ws, empty)
    assert len(problems) == len(ws.members)
    assert all("missing from lockfile" in p for p in problems)


# --------------------------------------------------------------------------- #
# Error paths
# --------------------------------------------------------------------------- #


def test_missing_root_manifest(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "no whisper.toml" in str(excinfo.value)


def test_root_without_workspace_table(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[package]\nname = "solo"\nversion = "0.1.0"\nentry = "main.wh"\n',
        encoding="utf-8",
    )
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "no [workspace] table" in str(excinfo.value)


def test_empty_or_invalid_members_and_exclude(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text("[workspace]\nmembers = []\n", encoding="utf-8")
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "non-empty list" in str(excinfo.value)

    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["a"]\nexclude = "a"\n', encoding="utf-8"
    )
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "whisper.toml").write_text(
        '[package]\nname = "a"\nversion = "0.1.0"\nentry = "main.wh"\n', encoding="utf-8"
    )
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "exclude must be a list" in str(excinfo.value)

    (tmp_path / "whisper.toml").write_text("[workspace]\n", encoding="utf-8")
    with pytest.raises(WorkspaceError):
        load_workspace(tmp_path)

    (tmp_path / "whisper.toml").write_text("not = [valid", encoding="utf-8")
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "invalid TOML" in str(excinfo.value)


def test_member_without_manifest_or_escaping_the_root(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["empty/*"]\n', encoding="utf-8"
    )
    (tmp_path / "empty" / "pkg").mkdir(parents=True)
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "has no whisper.toml" in str(excinfo.value)

    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["../outside"]\n', encoding="utf-8"
    )
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "escapes the workspace root" in str(excinfo.value)


def test_duplicate_member_names_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["a/*"]\n', encoding="utf-8"
    )
    make_member(tmp_path, "a/one", "dup")
    make_member(tmp_path, "a/two", "dup")
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "duplicate workspace member name" in str(excinfo.value)
    assert "a/one" in str(excinfo.value) and "a/two" in str(excinfo.value)


def test_nested_workspace_member_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["a/*"]\n', encoding="utf-8"
    )
    directory = make_member(tmp_path, "a/inner", "inner")
    (directory / "whisper.toml").write_text(
        '[workspace]\nmembers = ["x"]\n\n'
        '[package]\nname = "inner"\nversion = "0.1.0"\nentry = "main.wh"\n',
        encoding="utf-8",
    )
    with pytest.raises(WorkspaceError) as excinfo:
        load_workspace(tmp_path)
    assert "nested workspaces are not supported" in str(excinfo.value)


def test_invalid_member_manifest_surfaces_manifest_errors(tmp_path: Path) -> None:
    (tmp_path / "whisper.toml").write_text(
        '[workspace]\nmembers = ["a"]\n', encoding="utf-8"
    )
    directory = tmp_path / "a"
    directory.mkdir()
    (directory / "whisper.toml").write_text(
        '[package]\nname = "Bad Name"\nversion = "nope"\nentry = "main.txt"\n',
        encoding="utf-8",
    )
    with pytest.raises(Exception) as excinfo:  # ManifestError extends ValueError
        load_workspace(tmp_path)
    assert "Bad Name" in str(excinfo.value) or "bad name" in str(excinfo.value).lower()


def main() -> int:
    import inspect
    import tempfile

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and inspect.isfunction(fn)
    ]
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as tmp:
            fn(Path(tmp))
        print(f"ok   {name}")
    print(f"{PASS_TOKEN} all {len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
