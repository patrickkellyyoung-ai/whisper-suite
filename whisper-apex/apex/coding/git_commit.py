"""APEX-073: traceable git commit builder.

Stages ONLY the task-scoped files that have been verified and commits them with
machine-readable trailers, so every commit can be traced back to the task that made it:

    <subject>

    <optional body>

    Task-Id: APEX-073
    Verified-Files: 2

Guarantees (each is enforced and tested against a real git repository):

* **Only intended files are committed.**  The commit uses ``git commit --only -- <paths>``, so
  anything else already staged in the index stays staged and uncommitted, untracked files are
  never swept in, and the resulting commit is re-read from git and compared to the intended set
  (a mismatch is undone with a soft reset and reported).
* **Only verified files.**  Every requested file must appear in ``verified_files``; an
  unverified file aborts before git is touched.
* **Path safety.**  Absolute paths, ``..`` escapes, paths inside ``.git`` and links that resolve
  outside the repository are rejected.
* **Nothing surprising.**  No empty commits, no committing mid-merge/rebase/cherry-pick or on a
  detached HEAD (unless explicitly allowed), no ``--no-verify`` (hooks run), no ``git add -f``
  (ignored files are refused), no interactive editor or credential prompts.
* **Injection-proof trailers.**  The task id is validated against a strict pattern and the
  message may not carry its own ``Task-Id`` trailer.

``plan_commit`` performs every check and reports what would be committed without changing
anything (useful for a diff-approval step); ``commit_task`` does it; ``commits_for_task`` reads
the history back by trailer.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.contracts import ApexError  # noqa: E402

PASS_TOKEN = "APEX-073 PASS"
TASK_TRAILER = "Task-Id"
VERIFIED_TRAILER = "Verified-Files"
_TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}")
_GIT_TIMEOUT = 120


class GitCommitError(ApexError):
    """A commit was refused or failed.  ``code`` says why; the repository is left as it was found."""

    def __init__(self, code: str, message: str, *, cause: Optional[str] = None):
        super().__init__(code, message, recoverable=code != "GIT_COMMIT_GIT_FAILED", cause=cause)


# ------------------------------------------------------------------------------ git plumbing
def _env() -> dict:
    env = dict(os.environ)
    env.update(GIT_TERMINAL_PROMPT="0", GIT_EDITOR="true", GIT_PAGER="cat", LC_ALL="C")
    return env


def _git(repo: Path, *args: str, check: bool = True, identity: Optional[tuple] = None,
         stdin_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    prefix = ["git", "-C", str(repo), "-c", "core.quotepath=off"]
    if identity:
        name, email = identity
        prefix += ["-c", f"user.name={name}", "-c", f"user.email={email}"]
    try:
        kw = {"input": stdin_bytes} if stdin_bytes is not None else {"stdin": subprocess.DEVNULL}
        proc = subprocess.run(prefix + list(args), capture_output=True, check=False, env=_env(),
                              timeout=_GIT_TIMEOUT, **kw)
    except FileNotFoundError as exc:
        raise GitCommitError("GIT_COMMIT_NO_GIT", "git executable not found") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitCommitError("GIT_COMMIT_GIT_FAILED", f"git {args[0]} timed out") from exc
    if check and proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip() or proc.stdout.decode("utf-8", "replace").strip()
        raise GitCommitError("GIT_COMMIT_GIT_FAILED", f"git {' '.join(args[:2])} failed: {err}", cause=err)
    return proc


def _out(repo: Path, *args: str) -> str:
    return _git(repo, *args).stdout.decode("utf-8", "replace")


def _repo_root(path: Path) -> Path:
    if not path.is_dir():
        raise GitCommitError("GIT_COMMIT_NOT_A_REPO", f"not a directory: {path}")
    proc = _git(path, "rev-parse", "--show-toplevel", check=False)
    if proc.returncode != 0:
        raise GitCommitError("GIT_COMMIT_NOT_A_REPO", f"not a git repository: {path}")
    return Path(proc.stdout.decode("utf-8").strip()).resolve()


def _git_dir(repo: Path) -> Path:
    gd = Path(_out(repo, "rev-parse", "--absolute-git-dir").strip())
    return gd


def _in_progress_operation(repo: Path) -> Optional[str]:
    gd = _git_dir(repo)
    for marker, name in (("MERGE_HEAD", "merge"), ("CHERRY_PICK_HEAD", "cherry-pick"), ("REVERT_HEAD", "revert"),
                         ("rebase-merge", "rebase"), ("rebase-apply", "rebase/am")):
        if (gd / marker).exists():
            return name
    return None


# ------------------------------------------------------------------------------ validation
def validate_task_id(task_id: str) -> str:
    if not isinstance(task_id, str) or not _TASK_ID_RE.fullmatch(task_id):
        raise GitCommitError("GIT_COMMIT_BAD_TASK_ID",
                             f"task id must match {_TASK_ID_RE.pattern}, got {task_id!r}")
    return task_id


def _split_message(message: str) -> tuple:
    if not isinstance(message, str) or "\x00" in message:
        raise GitCommitError("GIT_COMMIT_BAD_MESSAGE", "commit message must be text without NUL bytes")
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise GitCommitError("GIT_COMMIT_BAD_MESSAGE", "commit message is empty")
    subject, _, body = text.partition("\n")
    subject = subject.strip()
    if not subject:
        raise GitCommitError("GIT_COMMIT_BAD_MESSAGE", "commit subject line is empty")
    for line in text.splitlines():
        key = line.split(":", 1)[0].strip().lower()
        if ":" in line and key in (TASK_TRAILER.lower(), VERIFIED_TRAILER.lower()):
            raise GitCommitError("GIT_COMMIT_BAD_MESSAGE",
                                 f"message must not contain its own {line.split(':', 1)[0].strip()} trailer")
    return subject, body.strip()


def _normalise_paths(repo: Path, files: Iterable[str]) -> list:
    """Repo-relative POSIX paths, de-duplicated and order-preserving; rejects anything unsafe."""
    out, seen = [], set()
    for raw in files:
        if not isinstance(raw, (str, os.PathLike)) or not str(raw).strip() or "\x00" in str(raw):
            raise GitCommitError("GIT_COMMIT_BAD_PATH", f"invalid file path: {raw!r}")
        p = Path(raw)
        if p.is_absolute():
            try:
                p = p.resolve(strict=False).relative_to(repo)
            except ValueError:
                raise GitCommitError("GIT_COMMIT_BAD_PATH", f"{raw} is outside the repository") from None
        parts = [x for x in p.parts if x not in (".",)]
        if ".." in parts:
            raise GitCommitError("GIT_COMMIT_BAD_PATH", f"{raw} escapes the repository")
        if not parts or parts[0].lower() == ".git":
            raise GitCommitError("GIT_COMMIT_BAD_PATH", f"{raw} is inside .git or empty")
        rel = Path(*parts)
        real = (repo / rel).resolve(strict=False)
        try:
            real.relative_to(repo)
        except ValueError:
            raise GitCommitError("GIT_COMMIT_BAD_PATH", f"{raw} resolves outside the repository (link escape)") from None
        key = rel.as_posix()
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _canon(p: str) -> str:
    return Path(p).as_posix().lstrip("./")


# ------------------------------------------------------------------------------ plan / commit
@dataclass
class CommitPlan:
    repo: str
    task_id: str
    branch: Optional[str]
    to_commit: list = field(default_factory=list)       # files with real changes, will be committed
    unchanged: list = field(default_factory=list)       # requested but identical to HEAD
    left_staged: list = field(default_factory=list)     # staged by someone else; will NOT be committed
    left_untracked: list = field(default_factory=list)  # untracked and not requested; will NOT be committed

    @property
    def nothing_to_commit(self) -> bool:
        return not self.to_commit


@dataclass
class CommitResult:
    committed: bool
    task_id: str
    sha: Optional[str] = None
    branch: Optional[str] = None
    subject: str = ""
    files: dict = field(default_factory=dict)           # path -> git status letter (A/M/D/R...)
    unchanged: list = field(default_factory=list)
    left_staged: list = field(default_factory=list)
    left_untracked: list = field(default_factory=list)
    trailers: dict = field(default_factory=dict)


def _status_entries(repo: Path) -> list:
    # --no-renames: report a rename as a delete + an add, so each path is judged on its own
    raw = _git(repo, "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all").stdout.split(b"\0")
    entries = []
    for e in raw:
        if e:
            entries.append((chr(e[0]), chr(e[1]), e[3:].decode("utf-8", "surrogateescape")))
    return entries


def plan_commit(repo_path, task_id: str, files: Iterable[str], verified_files: Iterable[str], *,
                allow_detached: bool = False) -> CommitPlan:
    """Run every safety check and report exactly what ``commit_task`` would do.  Changes nothing."""
    validate_task_id(task_id)
    repo = _repo_root(Path(repo_path))
    wanted = _normalise_paths(repo, files)
    if not wanted:
        raise GitCommitError("GIT_COMMIT_NO_FILES", "no files were given to commit")
    verified = {_canon(p) for p in _normalise_paths(repo, verified_files)}
    unverified = [f for f in wanted if _canon(f) not in verified]
    if unverified:
        raise GitCommitError("GIT_COMMIT_UNVERIFIED",
                             "refusing to commit unverified file(s): " + ", ".join(unverified))
    op = _in_progress_operation(repo)
    if op:
        raise GitCommitError("GIT_COMMIT_OPERATION_IN_PROGRESS", f"a {op} is in progress; finish or abort it first")
    branch_proc = _git(repo, "symbolic-ref", "--quiet", "--short", "HEAD", check=False)
    branch = branch_proc.stdout.decode().strip() if branch_proc.returncode == 0 else None
    if branch is None and not allow_detached:
        raise GitCommitError("GIT_COMMIT_DETACHED_HEAD", "HEAD is detached; pass allow_detached=True to commit anyway")

    # `check-ignore -z` only works with --stdin.  Exit 0 = some ignored, 1 = none; anything else is a real error.
    stdin = b"\0".join(w.encode("utf-8", "surrogateescape") for w in wanted) + b"\0"
    ignored = _git(repo, "check-ignore", "-z", "--stdin", check=False, stdin_bytes=stdin)
    if ignored.returncode not in (0, 1):
        raise GitCommitError("GIT_COMMIT_GIT_FAILED", "git check-ignore failed: "
                             + ignored.stderr.decode("utf-8", "replace").strip())
    ign = [x.decode("utf-8", "surrogateescape") for x in ignored.stdout.split(b"\0") if x]
    # An ignored path that is already tracked is committable; only untracked+ignored is refused.
    tracked = {x.decode("utf-8", "surrogateescape")
               for x in _git(repo, "ls-files", "-z", "--", *wanted).stdout.split(b"\0") if x}
    bad_ignored = [x for x in ign if x not in tracked]
    if bad_ignored:
        raise GitCommitError("GIT_COMMIT_IGNORED_FILE",
                             "refusing to force-add ignored file(s): " + ", ".join(bad_ignored))

    plan = CommitPlan(str(repo), task_id, branch)
    changed = {}
    for x, y, name in _status_entries(repo):
        changed[name] = (x, y)
    wanted_set = set(wanted)
    for f in wanted:
        if f in changed:
            plan.to_commit.append(f)
        elif (repo / f).exists() or f in tracked:
            plan.unchanged.append(f)
        else:
            raise GitCommitError("GIT_COMMIT_NO_SUCH_FILE", f"{f} does not exist and is not tracked")
    for name, (x, y) in changed.items():
        if name in wanted_set:
            continue
        if x == "?" and y == "?":
            plan.left_untracked.append(name)
        elif x not in " ?":
            plan.left_staged.append(name)
    return plan


def commit_task(repo_path, task_id: str, files: Iterable[str], message: str, verified_files: Iterable[str], *,
                identity: Optional[tuple] = None, allow_detached: bool = False) -> CommitResult:
    """Commit exactly ``files`` (all must be in ``verified_files``) with Task-Id trailers."""
    files = list(files)
    subject, body = _split_message(message)
    plan = plan_commit(repo_path, task_id, files, verified_files, allow_detached=allow_detached)
    repo = Path(plan.repo)
    base = CommitResult(False, task_id, branch=plan.branch, subject=subject, unchanged=plan.unchanged,
                        left_staged=plan.left_staged, left_untracked=plan.left_untracked)
    if plan.nothing_to_commit:
        return base  # nothing differs from HEAD: never create an empty commit

    head_before = _git(repo, "rev-parse", "--verify", "--quiet", "HEAD", check=False).stdout.decode().strip() or None
    # A path already deleted from both worktree and index (e.g. after `git mv`) has nothing left to
    # add; `git add` would reject its pathspec.  `commit --only` still records its deletion from HEAD.
    in_index = {x.decode("utf-8", "surrogateescape")
                for x in _git(repo, "ls-files", "-z", "--", *plan.to_commit).stdout.split(b"\0") if x}
    to_add = [f for f in plan.to_commit if (repo / f).exists() or f in in_index]
    if to_add:
        _git(repo, "add", "-A", "--", *to_add)
    trailers = {TASK_TRAILER: task_id, VERIFIED_TRAILER: str(len(plan.to_commit))}
    full = subject + ("\n\n" + body if body else "")
    cmd = ["commit", "--only", "-q", "-m", full]
    for k, v in trailers.items():
        cmd += ["--trailer", f"{k}: {v}"]
    cmd += ["--", *plan.to_commit]
    try:
        _git(repo, *cmd, identity=identity)
    except GitCommitError:
        if to_add:  # unstage what we staged; leave the work
            _git(repo, "reset", "-q", "--", *to_add, check=False)
        raise

    sha = _out(repo, "rev-parse", "HEAD").strip()
    committed = _committed_files(repo, sha)
    if set(committed) != set(plan.to_commit):
        # Defensive: should be impossible with --only.  Undo the commit, keep every change in the index.
        if head_before:
            _git(repo, "reset", "--soft", head_before, check=False)
        raise GitCommitError("GIT_COMMIT_SCOPE_MISMATCH",
                             f"commit contained {sorted(committed)} but intended {sorted(plan.to_commit)}; undone")
    base.committed, base.sha, base.files, base.trailers = True, sha, committed, trailers
    return base


def _committed_files(repo: Path, sha: str) -> dict:
    out = _git(repo, "diff-tree", "--root", "--no-renames", "--no-commit-id", "--name-status", "-r", "-z",
               sha).stdout.split(b"\0")
    files, i = {}, 0
    while i < len(out):
        status = out[i].decode()
        i += 1
        if not status:
            continue
        name = out[i].decode("utf-8", "surrogateescape")
        i += 1
        files[name] = status[0]
    return files


def commits_for_task(repo_path, task_id: str) -> list:
    """Every commit (newest first) whose ``Task-Id`` trailer is exactly ``task_id``."""
    validate_task_id(task_id)
    repo = _repo_root(Path(repo_path))
    if _git(repo, "rev-parse", "--verify", "--quiet", "HEAD", check=False).returncode != 0:
        return []
    out = _out(repo, "log", "--format=%H%x1f%(trailers:key=Task-Id,valueonly,separator=%x1e)%x1d")
    shas = []
    for rec in out.split("\x1d"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, _, tr = rec.partition("\x1f")
        if task_id in [t.strip() for t in tr.split("\x1e")]:
            shas.append(sha.strip())
    return shas


def main(argv: Optional[list] = None) -> int:
    with tempfile.TemporaryDirectory(prefix="apex073_") as tmp:
        repo = Path(tmp) / "repo"
        repo.mkdir()
        run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)  # noqa: E731
        run("init", "-q", "-b", "main")
        run("config", "user.email", "apex@example.com")
        run("config", "user.name", "apex")
        (repo / "a.py").write_text("a = 1\n")
        (repo / "b.py").write_text("b = 1\n")
        run("add", ".")
        run("commit", "-q", "-m", "initial")
        (repo / "a.py").write_text("a = 2\n")            # task file, verified
        (repo / "new.py").write_text("n = 1\n")          # task file, new
        (repo / "b.py").write_text("b = 2\n")            # someone else's change, staged
        (repo / "scratch.txt").write_text("tmp\n")       # untracked, not part of the task
        run("add", "b.py")
        res = commit_task(repo, "APEX-073", ["a.py", "new.py"], "Apply task change\n\nTwo files.", ["a.py", "new.py"])
        trailers = run("log", "-1", "--format=%(trailers)").stdout.strip().splitlines()
        print(f"commit {res.sha[:10]} on {res.branch}: {res.files}")
        print(f"trailers: {trailers}")
        print(f"left staged: {res.left_staged}; left untracked: {res.left_untracked}")
        assert res.committed and set(res.files) == {"a.py", "new.py"}
        assert res.left_staged == ["b.py"] and res.left_untracked == ["scratch.txt"]
        assert trailers == ["Task-Id: APEX-073", "Verified-Files: 2"]
        assert commits_for_task(repo, "APEX-073") == [res.sha]
        try:
            commit_task(repo, "APEX-073", ["b.py"], "no", ["a.py"])
            raise AssertionError("unverified file was committed")
        except GitCommitError as exc:
            assert exc.code == "GIT_COMMIT_UNVERIFIED"
        assert "b.py" in run("diff", "--cached", "--name-only").stdout
    print(f"{PASS_TOKEN}: task-scoped verified commit with Task-Id trailers; foreign staged work untouched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
