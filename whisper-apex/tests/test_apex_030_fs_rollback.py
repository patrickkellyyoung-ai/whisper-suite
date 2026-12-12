"""APEX-030 acceptance: snapshot & rollback restores modified/created/deleted files."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.fs_rollback import RollbackError, RollbackManager  # noqa: E402


@pytest.fixture()
def env(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    return RollbackManager(work, snapshot_dir=tmp_path / "snaps"), work


def test_modified_file_restored_atomically_with_mode(env):
    mgr, work = env
    f = work / "code.py"
    f.write_text("original\n")
    os.chmod(f, 0o640)
    mgr.begin_task("t1")
    mgr.record("t1", "code.py")
    f.write_text("broken edit\n")
    os.chmod(f, 0o777)
    report = mgr.rollback("t1")
    assert f.read_text() == "original\n"
    assert report.restored == ["code.py"]
    if os.name == "posix":  # Windows chmod only honors the readonly bit
        import stat
        assert stat.S_IMODE(f.stat().st_mode) == 0o640


def test_created_and_deleted_files_restored(env):
    mgr, work = env
    keep = work / "keep.txt"
    keep.write_bytes(bytes(range(256)))
    mgr.begin_task("t2")
    mgr.record("t2", "keep.txt")
    mgr.record("t2", "newfile.txt")  # absent at record time
    keep.unlink()                    # deleted after recording
    (work / "newfile.txt").write_text("created by failed task")
    report = mgr.rollback("t2")
    assert keep.read_bytes() == bytes(range(256))       # recreated byte-exact
    assert report.recreated == ["keep.txt"]
    assert not (work / "newfile.txt").exists()          # created file removed
    assert report.removed == ["newfile.txt"]


def test_binary_and_nested_tree_rollback(env):
    mgr, work = env
    sub = work / "pkg" / "mod"
    sub.mkdir(parents=True)
    (sub / "blob.bin").write_bytes(bytes(range(255, -1, -1)))
    (work / "pkg" / "a.txt").write_text("A")
    mgr.begin_task("t3")
    mgr.record_tree("t3", "pkg")
    (sub / "blob.bin").write_bytes(b"corrupt")
    (work / "pkg" / "a.txt").unlink()
    (sub / "extra.txt").write_text("extra")  # inside recorded tree, not recorded itself
    mgr.rollback("t3")
    assert (sub / "blob.bin").read_bytes() == bytes(range(255, -1, -1))
    assert (work / "pkg" / "a.txt").read_text() == "A"
    # Unrecorded extra file is left alone (rollback only touches recorded paths).
    assert (sub / "extra.txt").exists()


def test_context_manager_rolls_back_on_exception_and_commits_on_success(env):
    mgr, work = env
    f = work / "f.txt"
    f.write_text("v1")
    with pytest.raises(RuntimeError):
        with mgr.task("ctx") as task:
            mgr.record("ctx", "f.txt")
            f.write_text("v2-broken")
            raise RuntimeError("task failed")
    assert f.read_text() == "v1"
    with mgr.task("ctx2"):
        mgr.record("ctx2", "f.txt")
        f.write_text("v3-kept")
    assert f.read_text() == "v3-kept"
    with pytest.raises(RollbackError):  # committed task is gone
        mgr.rollback("ctx2")


def test_unchanged_files_reported_already_ok(env):
    mgr, work = env
    (work / "same.txt").write_text("same")
    mgr.record("t4", "same.txt")
    report = mgr.rollback("t4")
    assert report.already_ok == ["same.txt"]
    assert report.restored == [] and report.recreated == [] and report.removed == []


def test_outside_workdir_and_unknown_task_rejected(env, tmp_path):
    mgr, work = env
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    with pytest.raises(RollbackError):
        mgr.record("t5", outside)
    with pytest.raises(RollbackError):
        mgr.record("t5", "../outside.txt")
    with pytest.raises(RollbackError):
        mgr.rollback("never-began")


def test_persistence_across_manager_instances(env, tmp_path):
    mgr, work = env
    f = work / "persist.txt"
    f.write_text("before")
    mgr.record("task-persist", "persist.txt")
    f.write_text("after")
    mgr2 = RollbackManager(work, snapshot_dir=tmp_path / "snaps")
    report = mgr2.rollback("task-persist")  # manifest+blobs on disk, fresh manager
    assert f.read_text() == "before" and report.restored == ["persist.txt"]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: modified/created/deleted files restored atomically after a failed task")
        print("APEX-030 PASS: filesystem snapshot & rollback")
    raise SystemExit(rc)
