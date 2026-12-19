"""Tests for APEX2-115-R2: Windows standalone launcher and installer."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.multimodal.win_launcher_v2 import (  # noqa: E402
    ERR_BAD_MANIFEST,
    ERR_NO_SOURCE,
    ERR_NOT_DIR,
    ERR_OVERLAP,
    ERR_SYSTEM_DIR,
    LAUNCHER,
    MANIFEST,
    InstallError,
    install,
    launch_command,
    launcher_text,
    plan_install,
    uninstall,
)

IS_WINDOWS = sys.platform == "win32"


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "src_tree"
    pkg = src / "apex"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(
        "import sys\nprint('APEX RUNNING', sys.argv[1:])\n", encoding="utf-8")
    (pkg / "sub" / "core.py").write_text("VALUE = 42\n", encoding="utf-8")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "junk.pyc").write_bytes(b"x")
    return src


@pytest.fixture
def prefix(tmp_path):
    return tmp_path / "install_here"


# ---- planning and refusals ---------------------------------------------------

def test_plan_lists_package_files_and_launcher_but_skips_pycache(source, prefix):
    targets = [p.target.relative_to(prefix).as_posix() for p in plan_install(source, prefix)]
    assert "apex/__init__.py" in targets
    assert "apex/sub/core.py" in targets
    assert LAUNCHER in targets and MANIFEST in targets
    assert not any("__pycache__" in t for t in targets)


def test_plan_writes_nothing_to_disk(source, prefix):
    plan_install(source, prefix)
    assert not prefix.exists()


def test_missing_package_is_refused(tmp_path, prefix):
    empty = tmp_path / "empty_src"
    empty.mkdir()
    with pytest.raises(InstallError) as e:
        plan_install(empty, prefix)
    assert e.value.code == ERR_NO_SOURCE


def test_prefix_that_is_a_file_is_refused(source, tmp_path):
    f = tmp_path / "afile"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(InstallError) as e:
        plan_install(source, f)
    assert e.value.code == ERR_NOT_DIR


def test_prefix_inside_source_is_refused(source):
    with pytest.raises(InstallError) as e:
        plan_install(source, source / "apex" / "inside")
    assert e.value.code == ERR_OVERLAP


def test_source_inside_prefix_is_refused(source):
    with pytest.raises(InstallError) as e:
        plan_install(source, source.parent)
    assert e.value.code == ERR_OVERLAP


@pytest.mark.skipif(not IS_WINDOWS, reason="system directories are Windows paths")
def test_system_directory_is_refused(source):
    windir = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    with pytest.raises(InstallError) as e:
        plan_install(source, windir / "APEX_TEST_DO_NOT_CREATE")
    assert e.value.code == ERR_SYSTEM_DIR
    assert not (windir / "APEX_TEST_DO_NOT_CREATE").exists()


# ---- install ----------------------------------------------------------------

def test_install_copies_package_and_writes_launcher_and_manifest(source, prefix):
    written = install(source, prefix, python=sys.executable)
    assert (prefix / "apex" / "sub" / "core.py").read_text(encoding="utf-8") == "VALUE = 42\n"
    assert (prefix / LAUNCHER).is_file()
    manifest = json.loads((prefix / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["files"] == written
    assert "apex/sub/core.py" in manifest["files"]


def test_launcher_runs_isolated_mode_and_points_at_prefix(prefix):
    text = launcher_text(prefix, python=r"C:\Python312\python.exe")
    assert ' -I -c "' in text
    assert f"sys.path.insert(0, r'{prefix}')" in text
    assert f'set "APEX_HOME={prefix}"' in text
    assert text.startswith("@echo off")


def test_launcher_text_quotes_the_interpreter_path(prefix):
    line = [l for l in launcher_text(prefix, python=r"C:\Program Files\Py\python.exe").splitlines()
            if " -I -c " in l][0]
    assert line.startswith('"C:\\Program Files\\Py\\python.exe"')


def test_installed_app_actually_runs_through_launch_command(source, prefix):
    install(source, prefix, python=sys.executable)
    argv = launch_command(prefix)
    res = subprocess.run(argv + ["--check"], cwd=str(prefix), capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    assert "APEX RUNNING ['--check']" in res.stdout


def test_reinstall_over_an_existing_install_is_idempotent(source, prefix):
    first = install(source, prefix, python=sys.executable)
    second = install(source, prefix, python=sys.executable)
    assert first == second
    assert (prefix / "apex" / "sub" / "core.py").is_file()


# ---- uninstall --------------------------------------------------------------

def test_uninstall_removes_only_manifest_files_and_keeps_user_data(source, prefix):
    install(source, prefix, python=sys.executable)
    user_file = prefix / "user_notes.txt"
    user_file.write_text("mine", encoding="utf-8")
    removed = uninstall(prefix)
    assert "apex/sub/core.py" in removed
    assert not (prefix / "apex" / "sub" / "core.py").exists()
    assert not (prefix / LAUNCHER).exists()
    assert user_file.read_text(encoding="utf-8") == "mine"
    assert prefix.exists()  # kept because it holds user data


def test_uninstall_removes_emptied_directories(source, prefix):
    install(source, prefix, python=sys.executable)
    uninstall(prefix)
    assert not (prefix / "apex").exists()


def test_uninstall_without_manifest_is_refused(prefix):
    prefix.mkdir(parents=True)
    with pytest.raises(InstallError) as e:
        uninstall(prefix)
    assert e.value.code == ERR_BAD_MANIFEST


def test_manifest_with_path_traversal_is_refused_and_nothing_deleted(tmp_path, prefix):
    prefix.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    (prefix / MANIFEST).write_text(json.dumps({"files": ["../victim.txt"]}), encoding="utf-8")
    with pytest.raises(InstallError) as e:
        uninstall(prefix)
    assert e.value.code == ERR_BAD_MANIFEST
    assert victim.read_text(encoding="utf-8") == "keep me"


def test_manifest_with_absolute_path_is_refused(prefix, tmp_path):
    prefix.mkdir(parents=True)
    abs_target = tmp_path / "absolute_victim.txt"
    abs_target.write_text("keep", encoding="utf-8")
    (prefix / MANIFEST).write_text(json.dumps({"files": [str(abs_target)]}), encoding="utf-8")
    with pytest.raises(InstallError):
        uninstall(prefix)
    assert abs_target.read_text(encoding="utf-8") == "keep"


def test_corrupt_manifest_is_refused(prefix):
    prefix.mkdir(parents=True)
    (prefix / MANIFEST).write_text("{broken", encoding="utf-8")
    with pytest.raises(InstallError) as e:
        uninstall(prefix)
    assert e.value.code == ERR_BAD_MANIFEST


def test_install_then_uninstall_then_install_again_works(source, prefix):
    install(source, prefix, python=sys.executable)
    uninstall(prefix)
    install(source, prefix, python=sys.executable)
    assert (prefix / LAUNCHER).is_file()
