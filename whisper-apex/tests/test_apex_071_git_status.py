# APEX-071: git status and repository inspector tests.
#
# Acceptance: results match real `git status` in a temporary repository
# covering staged, unstaged, untracked, renamed, detached HEAD and an
# empty (no commit) repository.
#
# Run: python tests/test_apex_071_git_status.py
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.git_status import GitStatusError, inspect_repository  # noqa: E402


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return proc.stdout


def write(repo: Path, rel: str, text: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def git_truth(repo: Path) -> tuple[list[str], list[str], list[str]]:
    """Ground truth from the git CLI itself: staged, unstaged, untracked."""
    staged, unstaged, untracked = [], [], []
    for line in git(repo, "status", "--porcelain=v1", "--untracked-files=all").splitlines():
        x, y, name = line[0], line[1], line[3:]
        if " -> " in name:
            name = name.split(" -> ", 1)[1]
        if x == "?" and y == "?":
            untracked.append(name)
            continue
        if x != " ":
            staged.append(name)
        if y != " ":
            unstaged.append(name)
    return sorted(staged), sorted(unstaged), sorted(untracked)


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "tester")
    write(repo, "keep.txt", "one\n")
    write(repo, "edit.txt", "two\n")
    write(repo, "old_name.txt", "three\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "initial")
    return repo


def test_clean_repo_matches_git(repo: Path) -> None:
    st = inspect_repository(repo)
    assert st.branch == "main", st.branch
    head = git(repo, "rev-parse", "HEAD").strip()
    assert st.head == head, (st.head, head)
    assert st.clean, st
    assert Path(st.root).resolve() == repo.resolve(), (st.root, repo)


def test_mixed_changes_match_git(repo: Path) -> None:
    write(repo, "edit.txt", "two changed\n")          # unstaged modification
    write(repo, "staged.txt", "new and staged\n")
    git(repo, "add", "staged.txt")                    # staged addition
    git(repo, "mv", "old_name.txt", "new_name.txt")   # staged rename
    write(repo, "untracked/deep.txt", "x\n")          # untracked, nested
    st = inspect_repository(repo)
    staged, unstaged, untracked = git_truth(repo)
    assert sorted(st.staged) == staged, (st.staged, staged)
    assert sorted(st.unstaged) == unstaged, (st.unstaged, unstaged)
    assert sorted(st.untracked) == untracked, (st.untracked, untracked)
    assert "new_name.txt" in st.staged, st.staged
    assert "old_name.txt" not in st.staged, st.staged
    assert "untracked/deep.txt" in st.untracked, st.untracked
    assert not st.clean


def test_detached_head(repo: Path) -> None:
    sha = git(repo, "rev-parse", "HEAD").strip()
    git(repo, "checkout", "-q", "--detach", sha)
    st = inspect_repository(repo)
    assert st.branch is None, st.branch
    assert st.head == sha, (st.head, sha)


def test_empty_repo_has_no_head(root: Path) -> None:
    repo = root / "empty"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "trunk")
    write(repo, "a.txt", "a\n")
    st = inspect_repository(repo)
    assert st.head is None, st.head
    assert st.branch == "trunk", st.branch
    assert st.untracked == ["a.txt"], st.untracked


def test_not_a_repo_raises(root: Path) -> None:
    plain = root / "plain"
    plain.mkdir()
    try:
        inspect_repository(plain)
    except GitStatusError:
        return
    # A temp directory can sit inside another git repo; only fail if it is not.
    try:
        git(plain, "rev-parse", "--show-toplevel")
    except subprocess.CalledProcessError:
        raise AssertionError("expected GitStatusError outside a repository")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = make_repo(root)
        test_clean_repo_matches_git(repo)
        test_mixed_changes_match_git(repo)
        test_detached_head(repo)
        test_empty_repo_has_no_head(root)
        test_not_a_repo_raises(root)
    print("APEX-071 git_status: 5 passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
