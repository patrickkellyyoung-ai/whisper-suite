# APEX-074: git merge conflict detection & handling tests.
#
# Acceptance: a real merge conflict in a real repository is detected and
# reported cleanly - conflicted paths, unmerged index stages, and both
# sides of every conflict region - while no change is silently discarded.
# Malformed marker blocks are rejected, dirty trees refuse to merge, and
# an abort restores the exact pre-merge bytes and HEAD.
#
# Run: python tests/test_apex_074_git_merge.py
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.git_merge import (  # noqa: E402
    GitMergeError,
    abort,
    complete_merge,
    contains_conflict_markers,
    inspect_merge,
    merge,
    parse_conflict_markers,
    write_resolution,
)


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace')}")
    return proc.stdout.decode("utf-8", errors="replace").strip()


def git_ok(repo: Path, *args: str) -> bool:
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, check=False).returncode == 0


def init_repo(root: Path, files: dict[str, str] | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "APEX Test")
    git(root, "config", "user.email", "apex@test.local")
    git(root, "config", "commit.gpgsign", "false")
    git(root, "config", "core.autocrlf", "false")
    for rel, text in (files or {}).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")


def commit_file(root: Path, rel: str, text: str, message: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")
    git(root, "add", "--", rel)
    git(root, "commit", "-q", "-m", message)


def parents(repo: Path) -> list[str]:
    return git(repo, "rev-list", "--parents", "-n", "1", "HEAD").split()[1:]


# --------------------------------------------------------------------------
def test_real_merge_conflict_is_detected_and_reported():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        repo = Path(td) / "repo"
        init_repo(repo, {"app.py": "VALUE = 1\nNAME = 'base'\n",
                         "README.md": "# Demo\n"})

        git(repo, "checkout", "-q", "-b", "feature")
        commit_file(repo, "app.py", "VALUE = 2\nNAME = 'base'\n", "feature value")

        git(repo, "checkout", "-q", "main")
        commit_file(repo, "app.py", "VALUE = 3\nNAME = 'base'\n", "main value")

        head_before = git(repo, "rev-parse", "HEAD")
        before_bytes = (repo / "app.py").read_bytes()

        outcome = merge(repo, "feature")
        assert outcome.status == "conflict", outcome.to_dict()
        assert not outcome.clean
        assert outcome.head_before == head_before == outcome.head_after, (
            "a conflicted merge must not move HEAD")

        state = inspect_merge(repo)
        assert state.in_progress and state.merge_head
        assert state.conflicted_paths == ["app.py"], state.conflicted_paths

        conflicted = state.conflicts[0]
        # Real unmerged index stages: base, ours, theirs with blob SHAs.
        assert set(conflicted.stages) == {1, 2, 3}, conflicted.stages
        assert all(len(s["sha"]) == 40 for s in conflicted.stages.values())
        assert conflicted.has_markers

        assert len(conflicted.hunks) == 1, conflicted.to_dict()
        hunk = conflicted.hunks[0]
        assert hunk.ours_label == "HEAD", hunk.ours_label
        assert hunk.theirs_label == "feature", hunk.theirs_label
        assert hunk.ours_lines == ["VALUE = 3"], hunk.ours_lines
        assert hunk.theirs_lines == ["VALUE = 2"], hunk.theirs_lines
        assert hunk.start_line < hunk.separator_line < hunk.end_line

        # Nothing is silently discarded: the working file carries both sides.
        text = (repo / "app.py").read_text(encoding="utf-8")
        assert "<<<<<<<" in text and "=======" in text and ">>>>>>>" in text
        assert "VALUE = 3" in text and "VALUE = 2" in text
        assert before_bytes != (repo / "app.py").read_bytes()

        # Completing with unresolved conflicts is refused, not forced.
        try:
            complete_merge(repo)
        except GitMergeError as exc:
            assert "app.py" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("complete_merge accepted unresolved conflicts")

        # A marker-laden "resolution" is refused before touching the file.
        conflicted_bytes = (repo / "app.py").read_bytes()
        try:
            write_resolution(repo, "app.py", text)
        except GitMergeError as exc:
            assert "conflict markers" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("write_resolution accepted markers")
        assert (repo / "app.py").read_bytes() == conflicted_bytes

        # A genuine resolution stages cleanly and the merge commits.
        staged = write_resolution(repo, "app.py", "VALUE = 3\nNAME = 'base'\n")
        assert staged.endswith("app.py")
        assert not contains_conflict_markers((repo / "app.py").read_text())
        new_head = complete_merge(repo, message="merge feature")
        assert len(new_head) == 40
        assert git(repo, "rev-parse", "HEAD") == new_head != head_before
        merge_parents = parents(repo)
        assert len(merge_parents) == 2, merge_parents
        assert git(repo, "status", "--porcelain") == ""
        assert (repo / "app.py").read_text() == "VALUE = 3\nNAME = 'base'\n"
        assert not inspect_merge(repo).in_progress


def test_abort_restores_exact_pre_merge_state():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        repo = Path(td) / "repo"
        init_repo(repo, {"config.txt": "mode = base\nport = 80\n"})

        git(repo, "checkout", "-q", "-b", "left")
        commit_file(repo, "config.txt", "mode = left\nport = 80\n", "left")
        git(repo, "checkout", "-q", "main")
        commit_file(repo, "config.txt", "mode = right\nport = 80\n", "right")

        head_before = git(repo, "rev-parse", "HEAD")
        before = (repo / "config.txt").read_bytes()
        outcome = merge(repo, "left")
        assert outcome.status == "conflict"
        assert (repo / "config.txt").read_bytes() != before

        restored = abort(repo)
        assert restored == head_before
        assert (repo / "config.txt").read_bytes() == before, (
            "abort must restore the pre-merge bytes exactly")
        assert git_ok(repo, "rev-parse", "--verify", "--quiet", "MERGE_HEAD") is False
        assert git(repo, "status", "--porcelain") == ""
        assert not inspect_merge(repo).in_progress

        try:
            abort(repo)
        except GitMergeError as exc:
            assert "no merge in progress" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("abort without a merge should fail")


def test_clean_merge_is_staged_then_committed():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        repo = Path(td) / "repo"
        init_repo(repo, {"app.py": "x = 1\n", "README.md": "# Base\n"})

        git(repo, "checkout", "-q", "-b", "docs")
        commit_file(repo, "README.md", "# Base\n\nNew docs section.\n", "expand docs")
        git(repo, "checkout", "-q", "main")
        commit_file(repo, "app.py", "x = 2\n", "bump x")

        before = git(repo, "rev-parse", "HEAD")
        outcome = merge(repo, "docs", message="merge docs")
        assert outcome.status == "clean", outcome.to_dict()
        assert outcome.clean and outcome.conflicts == []
        assert inspect_merge(repo).in_progress, "clean merge should be staged"
        assert (repo / "README.md").read_text() == "# Base\n\nNew docs section.\n"

        head = complete_merge(repo, message="merge docs")
        assert head != before
        assert len(parents(repo)) == 2
        assert git(repo, "status", "--porcelain") == ""


def test_refuses_dirty_tree_and_unknown_branch():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        repo = Path(td) / "repo"
        init_repo(repo, {"app.py": "value = 0\n"})
        git(repo, "checkout", "-q", "-b", "other")
        commit_file(repo, "app.py", "value = 1\n", "other")
        git(repo, "checkout", "-q", "main")

        # Uncommitted local work must not be entangled with a merge.
        (repo / "app.py").write_text("value = 99\n", encoding="utf-8", newline="\n")
        head = git(repo, "rev-parse", "HEAD")
        try:
            merge(repo, "other")
        except GitMergeError as exc:
            assert "uncommitted" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("merge accepted a dirty working tree")
        assert git(repo, "rev-parse", "HEAD") == head
        assert not inspect_merge(repo).in_progress
        assert (repo / "app.py").read_text() == "value = 99\n"

        git(repo, "checkout", "--", "app.py")
        try:
            merge(repo, "does-not-exist")
        except GitMergeError as exc:
            assert "unknown branch" in str(exc), exc
        else:  # pragma: no cover
            raise AssertionError("merge accepted an unknown branch")


def test_marker_parser_handles_diff3_and_rejects_malformed():
    diff3 = (
        "line before\n"
        "<<<<<<< HEAD\nours one\n||||||| merged common ancestors\nbase one\n"
        "=======\ntheirs one\n>>>>>>> topic\n"
        "line after\n"
    )
    hunks = parse_conflict_markers(diff3)
    assert len(hunks) == 1
    h = hunks[0]
    assert h.ours_label == "HEAD" and h.base_label == "merged common ancestors"
    assert h.theirs_label == "topic"
    assert h.ours_lines == ["ours one"]
    assert h.base_lines == ["base one"]
    assert h.theirs_lines == ["theirs one"]
    assert h.start_line == 2 and h.end_line == 8
    assert contains_conflict_markers(diff3)
    assert not contains_conflict_markers("just a normal file\n======= not a marker\n")

    try:
        parse_conflict_markers("<<<<<<< HEAD\nno end marker\n")
    except GitMergeError as exc:
        assert "unterminated" in str(exc), exc
    else:  # pragma: no cover
        raise AssertionError("malformed conflict block was accepted")

    try:
        parse_conflict_markers(
            "<<<<<<< HEAD\nouter\n<<<<<<< HEAD\ninner\n=======\nx\n>>>>>>> b\n")
    except GitMergeError as exc:
        assert "nested" in str(exc), exc
    else:  # pragma: no cover
        raise AssertionError("nested conflict block was accepted")


def main() -> int:
    tests = [
        test_real_merge_conflict_is_detected_and_reported,
        test_abort_restores_exact_pre_merge_state,
        test_clean_merge_is_staged_then_committed,
        test_refuses_dirty_tree_and_unknown_branch,
        test_marker_parser_handles_diff3_and_rejects_malformed,
    ]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print(f"APEX-074 PASS: {len(tests)} tests - real git conflicts detected, "
          "both sides preserved, abort restores exact state")
    print("APEX074_GIT_MERGE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
