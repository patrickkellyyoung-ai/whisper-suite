"""APEX-060 acceptance: exact byte restoration after deliberate failure."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.change_rollback import RepoChangeRollback  # noqa: E402


@pytest.fixture()
def repo(tmp_path):
    work = tmp_path / "repo"
    (work / "src").mkdir(parents=True)
    (work / "src" / "main.py").write_bytes(b"print('v1')\n")
    (work / "src" / "bin.dat").write_bytes(bytes(range(256)))
    (work / "README.md").write_text("readme v1\n")
    return RepoChangeRollback(work, snapshot_dir=tmp_path / "snaps"), work


def test_rollback_restores_exact_bytes_after_failure(repo):
    rb, work = repo
    rb.begin_task("task-1")
    # Deliberate damage: modify one, delete one, create one, add nested dir.
    (work / "src" / "main.py").write_text("print('broken')\n")
    (work / "src" / "bin.dat").unlink()
    (work / "src" / "new_leak.py").write_text("leaked")
    (work / "README.md").write_text("readme v1\n")  # same bytes: untouched
    before_mtime = (work / "README.md").stat().st_mtime_ns

    diff = rb.diff("task-1")
    assert diff.modified == ["src/main.py"]
    assert diff.deleted == ["src/bin.dat"]
    assert diff.created == ["src/new_leak.py"]

    applied = rb.rollback("task-1")
    assert applied.modified == ["src/main.py"]
    assert (work / "src" / "main.py").read_bytes() == b"print('v1')\n"       # exact bytes
    assert (work / "src" / "bin.dat").read_bytes() == bytes(range(256))      # recreated exact
    assert not (work / "src" / "new_leak.py").exists()                       # created removed
    assert rb.verify_after("task-1", applied) is True
    # Untouched file was never rewritten.
    assert (work / "README.md").stat().st_mtime_ns == before_mtime


def test_context_manager_rolls_back_on_exception(repo):
    rb, work = repo
    with pytest.raises(RuntimeError):
        with rb.task("ctx-task"):
            (work / "README.md").write_text("corrupted")
            (work / "junk.txt").write_text("junk")
            raise RuntimeError("task blew up")
    assert (work / "README.md").read_text() == "readme v1\n"
    assert not (work / "junk.txt").exists()


def test_context_manager_commits_on_success(repo):
    rb, work = repo
    with rb.task("ok-task"):
        (work / "README.md").write_text("readme v2\n")
    assert (work / "README.md").read_text() == "readme v2\n"
    # Committed snapshot is gone: verify/diff no longer know the task.
    with pytest.raises(Exception):
        rb.diff("ok-task")


def test_clean_tree_diff_and_verify(repo):
    rb, work = repo
    rb.begin_task("clean")
    assert rb.diff("clean").clean is True
    assert rb.verify("clean") is True
    # Touch content identically (rewrite same bytes) -> still clean by hash.
    (work / "README.md").write_text("readme v1\n")
    assert rb.diff("clean").clean is True


def test_nested_created_directories_removed_files_only(repo):
    rb, work = repo
    rb.begin_task("nest")
    deep = work / "a" / "b"
    deep.mkdir(parents=True)
    (deep / "deep.py").write_text("deep")
    rb.rollback("nest")
    assert not (deep / "deep.py").exists()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: exact pre-task byte contents restored after deliberate failure")
        print("APEX-060 PASS: pre-task repository change rollback")
    raise SystemExit(rc)
