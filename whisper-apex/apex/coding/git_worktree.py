"""APEX-072: git branch/worktree isolator for parallel worker agents.

Gives each worker its own branch + linked worktree so concurrent
agents can edit, build, and test in isolation while the main
working tree stays untouched:

```python
manager = GitWorktreeManager(repo)
wt = manager.create("worker-a")          # branch + worktree, sibling dir
... edit + commit inside wt.path ...
manager.cleanup(wt)                      # worktree + branch removed
```

Worktrees are created as siblings of the repository
(``<repo>-worktrees/<branch>`` by default, overridable) - never
inside the scanned tree, so repo tooling (scanners, dep graphs)
never trips over nested checkouts. Removal is `git worktree remove`
(+ optional branch deletion); dirty worktrees refuse removal unless
``force=True``, so a worker's uncommitted work can't be destroyed by
accident. All git output failures raise `GitError` with stderr text.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class GitError(RuntimeError):
    """A git command failed (carries the captured stderr)."""


@dataclass
class WorktreeHandle:
    path: Path
    branch: str
    base_commit: str
    repo_root: Path

    def to_dict(self) -> dict:
        return {"path": str(self.path), "branch": self.branch,
                "base_commit": self.base_commit, "repo_root": str(self.repo_root)}


def _run_git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", "-C", str(root), *args],
                          capture_output=True, text=True, timeout=180)
    if check and proc.returncode != 0:
        raise GitError(
            f"git {' '.join(args)} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}")
    return proc


_UNSAFE_BRANCH_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_branch(branch: str) -> str:
    cleaned = _UNSAFE_BRANCH_CHARS.sub("-", branch).strip("-.")
    if not cleaned:
        raise GitError(f"branch name {branch!r} has no usable characters")
    return cleaned


class GitWorktreeManager:
    """Create/list/remove isolated worktrees for one repository."""

    def __init__(self, repo_root: str | Path, worktree_root: str | Path | None = None):
        self.repo_root = Path(repo_root).resolve()
        if not self.repo_root.is_dir():
            raise GitError(f"repository root does not exist: {self.repo_root}")
        proc = _run_git(self.repo_root, "rev-parse", "--git-dir", check=False)
        if proc.returncode != 0:
            raise GitError(f"not a git repository: {self.repo_root}")
        if worktree_root is None:
            worktree_root = self.repo_root.parent / (self.repo_root.name + "-worktrees")
        self.worktree_root = Path(worktree_root)

    # -- lifecycle ------------------------------------------------------------
    def create(self, branch: str, *, base: str = "HEAD",
               create_branch: bool = True) -> WorktreeHandle:
        """Create a worktree for `branch` at `base` and return its handle."""
        safe = _sanitize_branch(branch)
        dest = self.worktree_root / safe
        if dest.exists():
            raise GitError(f"worktree path already exists: {dest}")
        self.worktree_root.mkdir(parents=True, exist_ok=True)
        args = ["worktree", "add"]
        if create_branch:
            args += ["-b", branch]
        args += [str(dest), base]
        _run_git(self.repo_root, *args)
        proc = _run_git(self.repo_root, "rev-parse", "--short", "HEAD")
        base_commit = proc.stdout.strip()
        # Resolve the real commit in the new worktree (base may be a ref).
        proc = _run_git(dest, "rev-parse", "--short", "HEAD")
        return WorktreeHandle(path=dest, branch=branch,
                              base_commit=proc.stdout.strip(),
                              repo_root=self.repo_root)

    def list_worktrees(self) -> list[dict]:
        """Parse `git worktree list --porcelain` into plain dicts."""
        proc = _run_git(self.repo_root, "worktree", "list", "--porcelain")
        entries: list[dict] = []
        current: dict | None = None
        for line in proc.stdout.splitlines():
            if line.startswith("worktree "):
                if current is not None:
                    entries.append(current)
                current = {"path": line[len("worktree "):]}
            elif current is not None and line.startswith("HEAD "):
                current["head"] = line[len("HEAD "):]
            elif current is not None and line.startswith("branch "):
                current["branch"] = line[len("branch "):].removeprefix("refs/heads/")
            elif current is not None and line.strip() == "bare":
                current["bare"] = True
        if current is not None:
            entries.append(current)
        return entries

    def remove(self, target: WorktreeHandle | str | Path, *, force: bool = False) -> None:
        """Remove a worktree (refuses dirty trees unless force=True)."""
        path = Path(target.path if isinstance(target, WorktreeHandle) else target)
        args = ["worktree", "remove"]
        if force:
            args.append("--force")
        args.append(str(path))
        _run_git(self.repo_root, *args)

    def delete_branch(self, branch: str) -> None:
        _run_git(self.repo_root, "branch", "-D", branch)

    def cleanup(self, handle: WorktreeHandle, *, delete_branch: bool = True,
                force: bool = False) -> None:
        """Remove the worktree and (by default) its branch."""
        self.remove(handle, force=force)
        if delete_branch:
            proc = _run_git(self.repo_root, "branch", "--list", handle.branch, check=False)
            if proc.stdout.strip():
                self.delete_branch(handle.branch)

    # -- inspection -------------------------------------------------------------
    def status(self, worktree: WorktreeHandle | str | Path) -> list[str]:
        """Porcelain status lines inside a worktree."""
        path = Path(worktree.path if isinstance(worktree, WorktreeHandle) else worktree)
        proc = _run_git(path, "status", "--porcelain")
        return [ln for ln in proc.stdout.splitlines() if ln.strip()]

    def is_clean(self, worktree: WorktreeHandle | str | Path) -> bool:
        return not self.status(worktree)

    def branch_exists(self, branch: str) -> bool:
        proc = _run_git(self.repo_root, "branch", "--list", branch, check=False)
        return bool(proc.stdout.strip())


__all__ = [
    "GitError",
    "GitWorktreeManager",
    "WorktreeHandle",
]
