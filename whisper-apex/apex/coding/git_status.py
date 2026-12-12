"""APEX-071: git status and repository inspector.

Reads the real state of a git repository by invoking the local ``git``
binary (no parsing of ``.git`` internals):

* current branch name (None when HEAD is detached);
* HEAD commit SHA (None when the repository has no commits yet);
* staged, unstaged and untracked file lists, taken from
  ``git status --porcelain=v1 -z``.

Errors (not a repository, git missing, git failure) raise ``GitStatusError``.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path


class GitStatusError(RuntimeError):
    """Raised when the repository cannot be inspected."""


@dataclass
class GitStatus:
    root: str
    branch: str | None
    head: str | None
    staged: list[str] = field(default_factory=list)
    unstaged: list[str] = field(default_factory=list)
    untracked: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.staged or self.unstaged or self.untracked)


def _git(repo: Path, *args: str) -> bytes:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise GitStatusError("git executable not found") from exc
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise GitStatusError(f"git {' '.join(args)} failed: {msg}")
    return proc.stdout


def _optional(repo: Path, *args: str) -> str | None:
    """Run git and return stripped stdout, or None on a non-zero exit."""
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8").strip() or None


def inspect_repository(path: str | Path) -> GitStatus:
    """Return the real git state of the repository containing ``path``."""
    repo = Path(path)
    if not repo.is_dir():
        raise GitStatusError(f"not a directory: {repo}")

    root = _git(repo, "rev-parse", "--show-toplevel").decode("utf-8").strip()

    # Detached HEAD and an empty repository make these exit non-zero; that is
    # a valid state here, so the return code is checked directly.
    branch = _optional(repo, "symbolic-ref", "--quiet", "--short", "HEAD")
    head = _optional(repo, "rev-parse", "--verify", "--quiet", "HEAD")

    status = GitStatus(root=root, branch=branch, head=head)

    entries = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").split(b"\0")
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if not entry:
            continue
        x, y = chr(entry[0]), chr(entry[1])
        name = entry[3:].decode("utf-8", errors="surrogateescape")
        if x == "?" and y == "?":
            status.untracked.append(name)
            continue
        if x in "RC":
            # Rename/copy entries carry the origin path as the following NUL field.
            i += 1
        if x != " ":
            status.staged.append(name)
        if y != " ":
            status.unstaged.append(name)
    return status
