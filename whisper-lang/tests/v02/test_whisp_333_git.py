import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib.git_lib import GitError, Repository


def git(root, *arguments):
    child = subprocess.run(
        ["git", "--no-pager", "-C", str(root), *arguments], capture_output=True, timeout=20,
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
             "GIT_TERMINAL_PROMPT": "0"},
    )
    assert child.returncode == 0, child.stderr
    return child.stdout.decode("utf-8").strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-b", "test-main")
    git(tmp_path, "config", "user.name", "Whisper Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "commit.gpgsign", "false")
    git(tmp_path, "config", "core.autocrlf", "false")
    filename = tmp_path / "tracked file.txt"
    filename.write_text("first\n", encoding="utf-8")
    git(tmp_path, "add", "--", filename.name)
    git(tmp_path, "commit", "-m", "initial real commit")
    return tmp_path


def test_real_repo_branch_log_worktree_staging_and_untracked(repo):
    repository = Repository(repo)
    assert repository.root.resolve() == repo.resolve()
    assert repository.branch() == "test-main"
    commits = repository.log()
    assert len(commits) == 1
    assert commits[0].oid == git(repo, "rev-parse", "HEAD")
    assert commits[0].subject == "initial real commit" and commits[0].author == "Whisper Test"
    assert repository.status() == []
    (repo / "tracked file.txt").write_text("first\nsecond\n", encoding="utf-8")
    (repo / "untracked ; file.txt").write_text("new\n", encoding="utf-8")
    status = {entry.path: entry for entry in repository.status()}
    assert status["tracked file.txt"].worktree == "M"
    assert status["untracked ; file.txt"].index == "?"
    assert len(repository.status(include_untracked=False)) == 1
    assert "+second" in repository.diff(paths=["tracked file.txt"])
    git(repo, "add", "--", "tracked file.txt")
    assert repository.diff() == ""
    assert "+second" in repository.diff(staged=True)
    print("actual Git worktree/staging status, branch and commit metadata verified")


def test_real_rename_parsing_and_detached_head(repo):
    git(repo, "mv", "--", "tracked file.txt", "renamed file.txt")
    status = Repository(repo).status()
    assert len(status) == 1 and status[0].index == "R"
    assert status[0].path == "renamed file.txt"
    assert status[0].original_path == "tracked file.txt"
    git(repo, "commit", "-m", "rename file")
    git(repo, "checkout", "--detach", "HEAD")
    repository = Repository(repo)
    assert repository.branch() is None
    assert [commit.subject for commit in repository.log(2)] == ["rename file", "initial real commit"]


def test_literal_pathspec_and_revision_arguments_cannot_become_commands(repo):
    repository = Repository(repo)
    (repo / "tracked file.txt").write_text("changed\n", encoding="utf-8")
    assert repository.diff(paths=["*"]) == ""
    assert "+changed" in repository.diff(revision="HEAD", paths=["tracked file.txt"])
    with pytest.raises(GitError):
        repository.diff(revision="--output=must-not-exist")
    with pytest.raises(GitError):
        repository.diff(revision="HEAD;echo unsafe")
    assert not (repo / "must-not-exist").exists()
    with pytest.raises(ValueError):
        repository.diff(paths="../outside")
    with pytest.raises(ValueError):
        repository.diff(paths=["..\\outside"])
    with pytest.raises(ValueError):
        repository.log(True)
    assert git(repo, "rev-parse", "HEAD") == repository.log(1)[0].oid


def test_valid_empty_repository_and_explicit_nonrepo_failure(tmp_path):
    with pytest.raises(GitError, match="repository"):
        Repository(tmp_path)
    git(tmp_path, "init", "-b", "empty")
    repository = Repository(tmp_path)
    assert repository.branch() == "empty"
    assert repository.log() == [] and repository.status() == []


def test_real_whisper_program_can_inspect_repository(repo):
    from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

    source = f"""
pyimport whisper_lang.stdlib.git_lib as git
fn main():
    let repository = git.Repository({str(repo)!r})
    return repository.branch() + ":" + repository.log(1)[0].subject
"""
    assert execute_wh_with_pyimport(source) == "test-main:initial real commit"
