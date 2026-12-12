"""APEX-073: traceable git commit builder.

Acceptance: ``pytest tests/test_apex_073_git_commit.py`` -- commits only the intended, verified
files, with Task-Id metadata.  Every test drives the real ``git`` binary in a throwaway repository
and checks the outcome with independent git plumbing, never with the module's own bookkeeping.

Run:  python tests/test_apex_073_git_commit.py     (or pytest)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding import git_commit as gc  # noqa: E402
from apex.coding.git_commit import GitCommitError, commit_task, commits_for_task, plan_commit  # noqa: E402


def git(repo: Path, *args: str, check: bool = True) -> str:
    p = subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=off", *args], capture_output=True,
                       text=True, encoding="utf-8", check=False)
    if check and p.returncode != 0:
        raise AssertionError(f"git {args} failed: {p.stderr}")
    return p.stdout


def write(repo: Path, rel: str, text: str = "x\n") -> Path:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")
    return p


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    git(r, "config", "user.email", "apex@example.com")
    git(r, "config", "user.name", "apex tester")
    git(r, "config", "core.autocrlf", "false")
    write(r, "a.py", "a = 1\n")
    write(r, "b.py", "b = 1\n")
    write(r, "sub/c.py", "c = 1\n")
    git(r, "add", ".")
    git(r, "commit", "-q", "-m", "initial")
    return r


def head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").strip()


def staged(repo: Path) -> list:
    return sorted(x for x in git(repo, "diff", "--cached", "--name-only").splitlines() if x)


def last_commit_files(repo: Path) -> list:
    return sorted(x for x in git(repo, "show", "--name-only", "--format=", "HEAD").splitlines() if x)


# ================================================================================ scope
def test_commits_only_the_intended_files_with_task_trailers(repo):
    write(repo, "a.py", "a = 2\n")
    write(repo, "new.py", "n = 1\n")
    write(repo, "b.py", "b = 99\n")            # modified by someone else and staged
    git(repo, "add", "b.py")
    write(repo, "scratch.txt", "tmp\n")        # untracked, not in scope
    before = head(repo)
    res = commit_task(repo, "APEX-073", ["a.py", "new.py"], "Change a, add new", ["a.py", "new.py"])
    assert res.committed and res.sha == head(repo) and head(repo) != before
    assert git(repo, "rev-parse", "HEAD~1").strip() == before
    assert last_commit_files(repo) == ["a.py", "new.py"]            # ground truth from git
    assert res.files == {"a.py": "M", "new.py": "A"}
    assert staged(repo) == ["b.py"]                                  # foreign staged work untouched
    assert git(repo, "show", "HEAD:a.py") == "a = 2\n"
    assert git(repo, "show", "HEAD:b.py") == "b = 1\n"               # b.py's staged edit NOT committed
    assert (repo / "b.py").read_text() == "b = 99\n"                 # and still present on disk
    assert "scratch.txt" in git(repo, "status", "--porcelain")
    assert res.left_staged == ["b.py"] and res.left_untracked == ["scratch.txt"]


def test_trailers_are_real_git_trailers_and_subject_body_survive(repo):
    write(repo, "a.py", "a = 3\n")
    commit_task(repo, "APEX-073", ["a.py"], "Fix the thing\n\nLonger explanation\nover two lines.", ["a.py"])
    assert git(repo, "log", "-1", "--format=%s").strip() == "Fix the thing"
    assert "Longer explanation\nover two lines." in git(repo, "log", "-1", "--format=%b")
    assert git(repo, "log", "-1", "--format=%(trailers:key=Task-Id,valueonly)").strip() == "APEX-073"
    assert git(repo, "log", "-1", "--format=%(trailers:key=Verified-Files,valueonly)").strip() == "1"
    msg = git(repo, "log", "-1", "--format=%B").rstrip("\n")
    assert msg.endswith("Task-Id: APEX-073\nVerified-Files: 1")
    assert "\n\nTask-Id:" in msg                                     # separated from the body


def test_crlf_message_and_surrounding_whitespace_are_normalised(repo):
    write(repo, "a.py", "a = 4\n")
    commit_task(repo, "T-1", ["a.py"], "  Subject line  \r\n\r\nbody\r\n", ["a.py"])
    assert git(repo, "log", "-1", "--format=%s").strip() == "Subject line"
    assert "\r" not in git(repo, "log", "-1", "--format=%B")


def test_deleted_tracked_file_is_committed_as_deletion(repo):
    (repo / "b.py").unlink()
    res = commit_task(repo, "T-2", ["b.py"], "remove b", ["b.py"])
    assert res.files == {"b.py": "D"}
    assert "b.py" not in git(repo, "ls-files")


def test_rename_given_as_both_paths_is_one_clean_commit(repo):
    git(repo, "mv", "a.py", "renamed.py")
    res = commit_task(repo, "T-3", ["a.py", "renamed.py"], "rename", ["a.py", "renamed.py"])
    assert res.files == {"a.py": "D", "renamed.py": "A"}
    assert git(repo, "status", "--porcelain").strip() == ""


def test_unicode_spaces_and_dash_leading_filenames(repo):
    names = ["dir with space/f ile.py", "héllo_wörld.py", "-dash.py", "日本語.txt"]
    for n in names:
        write(repo, n, f"# {n}\n")
    res = commit_task(repo, "T-4", names, "odd names", names)
    assert sorted(res.files) == sorted(names)
    assert sorted(last_commit_files(repo)) == sorted(names)


def test_paths_are_normalised_deduplicated_and_absolute_inside_repo_ok(repo):
    write(repo, "sub/c.py", "c = 2\n")
    res = commit_task(repo, "T-5", ["sub\\c.py", "./sub/c.py", str(repo / "sub" / "c.py")], "c", ["sub/c.py"])
    assert res.files == {"sub/c.py": "M"}
    assert head(repo) == res.sha


def test_any_dotdot_component_is_rejected_even_if_it_stays_inside(repo):
    write(repo, "sub/c.py", "c = 2\n")
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-5b", ["sub/../sub/c.py"], "c", ["sub/c.py"])
    assert e.value.code == "GIT_COMMIT_BAD_PATH"


def test_many_files_in_one_commit(repo):
    names = [f"gen/f{i:03d}.py" for i in range(200)]
    for n in names:
        write(repo, n, f"v={n}\n")
    res = commit_task(repo, "T-6", names, "bulk", names)
    assert len(res.files) == 200 and len(last_commit_files(repo)) == 200
    assert res.trailers["Verified-Files"] == "200"


# ================================================================================ verification
def test_unverified_file_is_refused_and_repo_is_untouched(repo):
    write(repo, "a.py", "a = 2\n")
    write(repo, "b.py", "b = 2\n")
    h, idx = head(repo), staged(repo)
    for verified in ([], ["a.py"], ["b.py"], ["other.py"]):
        with pytest.raises(GitCommitError) as e:
            commit_task(repo, "T-7", ["a.py", "b.py"], "x", verified)
        assert e.value.code == "GIT_COMMIT_UNVERIFIED"
    assert head(repo) == h and staged(repo) == idx == []


def test_verified_superset_is_fine_but_only_requested_files_commit(repo):
    write(repo, "a.py", "a = 2\n")
    write(repo, "b.py", "b = 2\n")
    res = commit_task(repo, "T-8", ["a.py"], "just a", ["a.py", "b.py"])
    assert list(res.files) == ["a.py"] and "b.py" in git(repo, "status", "--porcelain")


def test_verification_matches_paths_regardless_of_spelling(repo):
    write(repo, "sub/c.py", "c = 2\n")
    assert commit_task(repo, "T-9", ["sub/c.py"], "c", ["sub\\c.py"]).committed


# ================================================================================ nothing to commit
def test_unchanged_files_never_create_an_empty_commit(repo):
    h = head(repo)
    res = commit_task(repo, "T-10", ["a.py", "b.py"], "noop", ["a.py", "b.py"])
    assert res.committed is False and res.sha is None and sorted(res.unchanged) == ["a.py", "b.py"]
    assert head(repo) == h


def test_mixed_changed_and_unchanged(repo):
    write(repo, "a.py", "a = 2\n")
    res = commit_task(repo, "T-11", ["a.py", "b.py"], "mix", ["a.py", "b.py"])
    assert res.committed and list(res.files) == ["a.py"] and res.unchanged == ["b.py"]


# ================================================================================ path safety
def test_bad_paths_are_rejected_before_git_is_touched(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("x")
    h = head(repo)
    bad = ["../outside.py", "sub/../../outside.py", str(outside), ".git/config", ".GIT/HEAD", "", "   ",
           "a\x00b.py", ".", None, 7]
    for p in bad:
        with pytest.raises(GitCommitError) as e:
            commit_task(repo, "T-12", [p], "x", [p] if isinstance(p, str) else ["a.py"])
        assert e.value.code in ("GIT_COMMIT_BAD_PATH",), (p, e.value.code)
    assert head(repo) == h and staged(repo) == []


def test_link_escaping_the_repo_is_rejected(repo, tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "secret.py").write_text("s = 1\n")
    link = repo / "escape"
    made = False
    try:
        os.symlink(target, link, target_is_directory=True)
        made = True
    except OSError:
        if os.name == "nt":
            made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                  capture_output=True).returncode == 0
    if not made:
        pytest.skip("host cannot create symlinks or junctions")
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-13", ["escape/secret.py"], "x", ["escape/secret.py"])
    assert e.value.code == "GIT_COMMIT_BAD_PATH" and "outside" in e.value.message


def test_missing_untracked_file_is_an_error(repo):
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-14", ["ghost.py"], "x", ["ghost.py"])
    assert e.value.code == "GIT_COMMIT_NO_SUCH_FILE"


def test_empty_file_list_is_an_error(repo):
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-15", [], "x", [])
    assert e.value.code == "GIT_COMMIT_NO_FILES"


def test_ignored_untracked_file_is_not_force_added(repo):
    write(repo, ".gitignore", "*.log\n")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "ignore")
    write(repo, "debug.log", "noise\n")
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-16", ["debug.log"], "x", ["debug.log"])
    assert e.value.code == "GIT_COMMIT_IGNORED_FILE"
    assert "debug.log" not in git(repo, "ls-files")


def test_tracked_file_matching_ignore_rule_is_still_committable(repo):
    write(repo, "keep.log", "1\n")
    git(repo, "add", "-f", "keep.log")
    git(repo, "commit", "-q", "-m", "tracked log")
    write(repo, ".gitignore", "*.log\n")
    write(repo, "keep.log", "2\n")
    assert commit_task(repo, "T-17", ["keep.log"], "update", ["keep.log"]).committed


# ================================================================================ repository states
def test_not_a_repository_and_missing_dir(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    env_before = os.environ.get("GIT_CEILING_DIRECTORIES")
    os.environ["GIT_CEILING_DIRECTORIES"] = str(tmp_path)  # stop git walking up into some parent repo
    try:
        with pytest.raises(GitCommitError) as e:
            commit_task(plain, "T-18", ["a.py"], "x", ["a.py"])
        assert e.value.code == "GIT_COMMIT_NOT_A_REPO"
    finally:
        if env_before is None:
            os.environ.pop("GIT_CEILING_DIRECTORIES", None)
        else:
            os.environ["GIT_CEILING_DIRECTORIES"] = env_before
    with pytest.raises(GitCommitError) as e:
        commit_task(tmp_path / "nope", "T-18", ["a.py"], "x", ["a.py"])
    assert e.value.code == "GIT_COMMIT_NOT_A_REPO"


def test_detached_head_refused_unless_allowed(repo):
    git(repo, "checkout", "-q", "--detach")
    write(repo, "a.py", "a = 2\n")
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-19", ["a.py"], "x", ["a.py"])
    assert e.value.code == "GIT_COMMIT_DETACHED_HEAD"
    res = commit_task(repo, "T-19", ["a.py"], "x", ["a.py"], allow_detached=True)
    assert res.committed and res.branch is None


def test_in_progress_merge_is_refused(repo):
    git(repo, "checkout", "-q", "-b", "side")
    write(repo, "a.py", "side\n")
    git(repo, "commit", "-qam", "side change")
    git(repo, "checkout", "-q", "main")
    write(repo, "a.py", "main\n")
    git(repo, "commit", "-qam", "main change")
    assert subprocess.run(["git", "-C", str(repo), "merge", "side"], capture_output=True).returncode != 0
    assert (Path(git(repo, "rev-parse", "--absolute-git-dir").strip()) / "MERGE_HEAD").exists()
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-20", ["b.py"], "x", ["b.py"])
    assert e.value.code == "GIT_COMMIT_OPERATION_IN_PROGRESS" and "merge" in e.value.message


def test_first_commit_in_an_empty_repository(tmp_path):
    r = tmp_path / "fresh"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    git(r, "config", "user.email", "a@b.c")
    git(r, "config", "user.name", "n")
    write(r, "one.py", "1\n")
    write(r, "two.py", "2\n")
    res = commit_task(r, "T-21", ["one.py"], "root commit", ["one.py"])
    assert res.committed and last_commit_files(r) == ["one.py"]
    assert "two.py" in git(r, "status", "--porcelain")
    assert commits_for_task(r, "T-21") == [res.sha]


# ================================================================================ hooks / identity / failure
def test_failing_pre_commit_hook_blocks_and_unstages_only_what_we_staged(repo):
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'hook says no' >&2\nexit 1\n", newline="\n")
    hook.chmod(0o755)
    write(repo, "a.py", "a = 2\n")
    write(repo, "b.py", "b = 2\n")
    git(repo, "add", "b.py")                       # someone else's staged change must survive
    h = head(repo)
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-22", ["a.py"], "x", ["a.py"])
    assert e.value.code == "GIT_COMMIT_GIT_FAILED" and "hook says no" in (e.value.cause or "")
    assert head(repo) == h
    assert staged(repo) == ["b.py"]                # a.py unstaged again, b.py still staged
    assert (repo / "a.py").read_text() == "a = 2\n"  # work preserved


def test_hooks_are_not_bypassed(repo):
    marker = repo / "hook_ran.txt"
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(f"#!/bin/sh\necho ran > '{marker.as_posix()}'\nexit 0\n", newline="\n")
    hook.chmod(0o755)
    write(repo, "a.py", "a = 2\n")
    assert commit_task(repo, "T-23", ["a.py"], "x", ["a.py"]).committed
    assert marker.exists()


def test_missing_identity_fails_cleanly_then_explicit_identity_works(repo, monkeypatch):
    for k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "EMAIL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git(repo, "config", "--unset", "user.name")
    git(repo, "config", "--unset", "user.email")
    git(repo, "config", "user.useConfigOnly", "true")
    write(repo, "a.py", "a = 2\n")
    h = head(repo)
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-24", ["a.py"], "x", ["a.py"])
    assert e.value.code == "GIT_COMMIT_GIT_FAILED" and head(repo) == h and staged(repo) == []
    res = commit_task(repo, "T-24", ["a.py"], "x", ["a.py"], identity=("Apex Bot", "bot@apex.test"))
    assert res.committed
    assert git(repo, "log", "-1", "--format=%an <%ae>").strip() == "Apex Bot <bot@apex.test>"


def test_scope_mismatch_is_undone_and_reported(repo, monkeypatch):
    write(repo, "a.py", "a = 2\n")
    h = head(repo)
    monkeypatch.setattr(gc, "_committed_files", lambda r, s: {"a.py": "M", "intruder.py": "A"})
    with pytest.raises(GitCommitError) as e:
        commit_task(repo, "T-25", ["a.py"], "x", ["a.py"])
    assert e.value.code == "GIT_COMMIT_SCOPE_MISMATCH"
    assert head(repo) == h                          # commit undone
    assert staged(repo) == ["a.py"]                 # work kept in the index, not lost
    assert (repo / "a.py").read_text() == "a = 2\n"


def test_git_missing_is_a_clean_error(repo, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(gc.subprocess, "run", boom)
    with pytest.raises(GitCommitError) as e:
        plan_commit(repo, "T-26", ["a.py"], ["a.py"])
    assert e.value.code == "GIT_COMMIT_NO_GIT"


# ================================================================================ message / task id integrity
def test_bad_task_ids_cannot_inject_trailers(repo):
    write(repo, "a.py", "a = 2\n")
    for tid in ("", " ", "X\nSigned-off-by: evil <e@x>", "X\r\nY", "a b", "-lead", "x" * 200, None, 5, "X;rm"):
        with pytest.raises(GitCommitError) as e:
            commit_task(repo, tid, ["a.py"], "x", ["a.py"])
        assert e.value.code == "GIT_COMMIT_BAD_TASK_ID", repr(tid)
    assert staged(repo) == []


def test_bad_messages_are_rejected(repo):
    write(repo, "a.py", "a = 2\n")
    for msg in ("", "   \n  ", "\r\n\r\n", "bad\x00nul", None, 3,
                "Subject\n\nTask-Id: SOMETHING-ELSE", "Subject\n\nverified-files: 99"):
        with pytest.raises(GitCommitError) as e:
            commit_task(repo, "T-27", ["a.py"], msg, ["a.py"])
        assert e.value.code == "GIT_COMMIT_BAD_MESSAGE", repr(msg)
    assert staged(repo) == []


def test_task_ids_with_separators_are_accepted(repo):
    write(repo, "a.py", "a = 2\n")
    assert commit_task(repo, "wave1/APEX-073:retry.2", ["a.py"], "x", ["a.py"]).committed


# ================================================================================ plan_commit / traceability
def test_plan_commit_is_side_effect_free_and_matches_the_commit(repo):
    write(repo, "a.py", "a = 2\n")
    write(repo, "n.py", "n\n")
    write(repo, "b.py", "b = 2\n")
    git(repo, "add", "b.py")
    snap = (head(repo), git(repo, "status", "--porcelain"), git(repo, "diff", "--cached"))
    plan = plan_commit(repo, "T-28", ["a.py", "n.py", "sub/c.py"], ["a.py", "n.py", "sub/c.py"])
    assert (head(repo), git(repo, "status", "--porcelain"), git(repo, "diff", "--cached")) == snap
    assert plan.to_commit == ["a.py", "n.py"] and plan.unchanged == ["sub/c.py"]
    assert plan.left_staged == ["b.py"] and plan.branch == "main" and not plan.nothing_to_commit
    res = commit_task(repo, "T-28", ["a.py", "n.py", "sub/c.py"], "go", ["a.py", "n.py", "sub/c.py"])
    assert sorted(res.files) == plan.to_commit


def test_commits_for_task_is_exact_ordered_and_trailer_based(repo):
    shas = []
    for i, tid in enumerate(["APEX-073", "APEX-0731", "APEX-073", "other"]):
        write(repo, "a.py", f"a = {i + 10}\n")
        shas.append(commit_task(repo, tid, ["a.py"], f"c{i}", ["a.py"]).sha)
    assert commits_for_task(repo, "APEX-073") == [shas[2], shas[0]]          # newest first, exact id only
    assert commits_for_task(repo, "APEX-0731") == [shas[1]]
    assert commits_for_task(repo, "APEX-07") == []
    write(repo, "a.py", "a = 99\n")
    git(repo, "commit", "-qam", "Task-Id: APEX-073 mentioned only in the subject")
    assert commits_for_task(repo, "APEX-073") == [shas[2], shas[0]]          # a mention is not a trailer


def test_result_fields_are_consistent(repo):
    write(repo, "a.py", "a = 2\n")
    res = commit_task(repo, "T-29", ["a.py"], "subject", ["a.py"])
    assert (res.task_id, res.subject, res.branch) == ("T-29", "subject", "main")
    assert res.trailers == {"Task-Id": "T-29", "Verified-Files": "1"}
    assert len(res.sha) == 40


def test_self_demo_main_prints_pass_token(capsys):
    assert gc.main([]) == 0
    assert gc.PASS_TOKEN in capsys.readouterr().out


def main() -> int:
    rc = int(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
    if rc == 0:
        print("APEX-073 PASS: git commit builder - scoped, verified, traceable commits (pytest suite green)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
