# APEX-072: git branch/worktree isolator tests.
#
# Acceptance: two workers edit concurrently without conflict. Real git
# repos in temp dirs: workers get isolated branches+worktrees, commit
# independently, the main tree stays pristine, and cleanup removes
# worktrees/branches exactly.
#
# Run: python tests/test_apex_072_git_worktree.py
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.git_worktree import GitError, GitWorktreeManager  # noqa: E402


def git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args],
                          capture_output=True, text=True, timeout=120)


def make_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    assert git(root, "init", "-q").returncode == 0
    git(root, "config", "user.email", "apex@test.local")
    git(root, "config", "user.name", "APEX Test")
    (root / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "shared.txt").write_text("base\n", encoding="utf-8")
    assert git(root, "add", "-A").returncode == 0
    assert git(root, "commit", "-q", "-m", "base").returncode == 0


def commit_all(wt: Path, message: str) -> None:
    assert git(wt, "add", "-A").returncode == 0
    assert git(wt, "commit", "-q", "-m", message).returncode == 0


# --------------------------------------------------------------------------
def test_two_workers_edit_concurrently_without_conflict():
    assert shutil.which("git"), "git is required for this acceptance test"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        repo = Path(td) / "repo"
        make_repo(repo)
        manager = GitWorktreeManager(repo)

        wa = manager.create("worker-a")
        wb = manager.create("worker-b")
        assert wa.path.is_dir() and wb.path.is_dir() and wa.path != wb.path
        assert wa.path != repo and wb.path != repo
        assert manager.branch_exists("worker-a") and manager.branch_exists("worker-b")

        # Concurrent isolated edits to DIFFERENT files.
        (wa.path / "app.py").write_text("VALUE = 100\n", encoding="utf-8")
        (wb.path / "shared.txt").write_text("worker-b was here\n", encoding="utf-8")
        (wb.path / "b_only.py").write_text("B = 2\n", encoding="utf-8")

        # Main tree is pristine while workers edit.
        assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
        assert (repo / "shared.txt").read_text(encoding="utf-8") == "base\n"
        assert manager.is_clean(repo)
        assert not manager.is_clean(wa) and not manager.is_clean(wb)

        commit_all(wa.path, "worker-a: bump VALUE")
        commit_all(wb.path, "worker-b: edit shared + add file")
        assert manager.is_clean(wa) and manager.is_clean(wb)

        # Each branch carries exactly its own commit.
        log_a = git(repo, "log", "--oneline", "worker-a", "-1").stdout
        log_b = git(repo, "log", "--oneline", "worker-b", "-1").stdout
        assert "worker-a" in log_a and "worker-b" in log_b

        by_branch = {e.get("branch"): e["path"].replace("\\", "/") for e in manager.list_worktrees()}
        assert by_branch["worker-a"].endswith("/worker-a"), by_branch
        assert by_branch["worker-b"].endswith("/worker-b"), by_branch

        manager.cleanup(wa)
        manager.cleanup(wb)
        assert not wa.path.exists() and not wb.path.exists()
        assert not manager.branch_exists("worker-a")
        assert not manager.branch_exists("worker-b")
        assert manager.is_clean(repo)
        assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_dirty_worktree_refuses_removal_without_force():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        repo = Path(td) / "repo"
        make_repo(repo)
        manager = GitWorktreeManager(repo)
        wt = manager.create("dirty-worker")
        (wt.path / "app.py").write_text("VALUE = 999\n", encoding="utf-8")  # uncommitted
        try:
            manager.remove(wt)
        except GitError:
            pass
        else:
            raise AssertionError("dirty worktree removed without force")
        manager.cleanup(wt, force=True)
        assert not wt.path.exists() and not manager.branch_exists("dirty-worker")


def test_errors_for_non_repo_and_duplicates():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        try:
            GitWorktreeManager(td)
        except GitError as exc:
            assert "not a git repository" in str(exc)
        else:
            raise AssertionError("non-repo accepted as manager root")

        repo = td / "repo"
        make_repo(repo)
        manager = GitWorktreeManager(repo)
        manager.create("dup")
        try:
            manager.create("dup")
        except GitError:
            pass
        else:
            raise AssertionError("duplicate branch/worktree accepted")
        # Cleanup leaves the manager able to reuse the branch name.
        handles = [e for e in manager.list_worktrees() if e.get("branch") == "dup"]
        assert handles
        from apex.coding.git_worktree import WorktreeHandle
        manager.cleanup(WorktreeHandle(path=Path(handles[0]["path"]), branch="dup",
                                       base_commit="", repo_root=repo))
        again = manager.create("dup")
        assert again.path.is_dir()
        manager.cleanup(again)


test_two_workers_edit_concurrently_without_conflict()
test_dirty_worktree_refuses_removal_without_force()
test_errors_for_non_repo_and_duplicates()

print("APEX-072 PASS: concurrent workers edit in isolated worktrees; main tree pristine; cleanup exact")
print("APEX072_GIT_WORKTREE_OK")
