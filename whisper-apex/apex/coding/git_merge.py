"""APEX-074: git merge conflict detection and handling.

Works against a real repository through the local ``git`` binary - no
invented state, no parsing of ``.git`` internals:

* :func:`merge` starts a controlled ``git merge --no-commit --no-ff``
  and reports one of two honest outcomes: ``clean`` (staged, ready to
  commit) or ``conflict`` (unmerged index entries). It refuses to start
  when the working tree has uncommitted changes, so an in-progress edit
  is never silently absorbed by a merge.
* :func:`inspect_merge` exposes the unmerged index entries (stage 1
  base / stage 2 ours / stage 3 theirs, with the real blob SHAs) and
  parses every conflict region in each conflicted file
  (``<<<<<<<`` / optional ``|||||||`` base / ``=======`` / ``>>>>>>>``)
  into :class:`ConflictHunk` objects with 1-based line numbers and both
  sides' exact content.
* :func:`write_resolution` refuses to write a "resolution" that still
  contains conflict markers, so a half-merged file cannot be staged as
  if it were resolved.
* :func:`complete_merge` refuses to commit while unmerged entries or
  markers remain; :func:`abort` restores the pre-merge state so no side
  of the merge is ever thrown away implicitly.

Nothing here discards changes: conflicts are surfaced with both sides
intact, and every destructive step (abort, completion) is an explicit
call that validates preconditions first.
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

MARKER_OURS = "<<<<<<<"
MARKER_BASE = "|||||||"
MARKER_SEPARATOR = "======="
MARKER_THEIRS = ">>>>>>>"

_MARKER_PREFIXES = (MARKER_OURS, MARKER_BASE, MARKER_SEPARATOR, MARKER_THEIRS)


class GitMergeError(RuntimeError):
    """A merge operation could not be performed safely."""


# ---------------------------------------------------------------------------
# conflict marker parsing
# ---------------------------------------------------------------------------
@dataclass
class ConflictHunk:
    """One conflict region inside a file, with both sides preserved."""

    start_line: int  # 1-based line of <<<<<<<
    ours_label: str
    ours_lines: list[str]
    separator_line: int
    theirs_label: str
    theirs_lines: list[str]
    end_line: int  # 1-based line of >>>>>>>
    base_label: str | None = None
    base_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start_line": self.start_line,
            "ours_label": self.ours_label,
            "ours": self.ours_lines,
            "base_label": self.base_label,
            "base": self.base_lines,
            "separator_line": self.separator_line,
            "theirs_label": self.theirs_label,
            "theirs": self.theirs_lines,
            "end_line": self.end_line,
        }


def contains_conflict_markers(text: str) -> bool:
    """True if `text` contains a real git conflict marker.

    ``<<<<<<<``, ``|||||||`` and ``>>>>>>>`` are matched by prefix (git
    appends a label); the ``=======`` separator must be exactly seven
    ``=`` characters, so ordinary prose or ruler lines are not mistaken
    for an unresolved conflict.
    """
    return any(line.startswith((MARKER_OURS, MARKER_BASE, MARKER_THEIRS))
               or line == MARKER_SEPARATOR
               for line in text.splitlines())


def parse_conflict_markers(text: str) -> list[ConflictHunk]:
    """Parse every conflict region in `text` preserving both sides.

    Raises :class:`GitMergeError` for a malformed region (opening marker
    with no separator or closing marker, or unclosed sections) instead
    of guessing at the content.
    """
    lines = text.splitlines()
    hunks: list[ConflictHunk] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith(MARKER_OURS):
            i += 1
            continue
        start_line = i + 1
        ours_label = line[len(MARKER_OURS):].strip()
        ours: list[str] = []
        base_label: str | None = None
        base: list[str] = []
        theirs: list[str] = []
        i += 1
        state = "ours"
        separator_line = 0
        theirs_label = ""
        end_line = 0
        while i < len(lines):
            current = lines[i]
            if state == "ours" and current.startswith(MARKER_BASE):
                base_label = current[len(MARKER_BASE):].strip()
                state = "base"
            elif state in ("ours", "base") and current.rstrip() == MARKER_SEPARATOR:
                separator_line = i + 1
                state = "theirs"
            elif state == "theirs" and current.startswith(MARKER_THEIRS):
                theirs_label = current[len(MARKER_THEIRS):].strip()
                end_line = i + 1
                break
            elif current.startswith(MARKER_OURS):
                raise GitMergeError(
                    f"nested conflict marker at line {i + 1} inside region "
                    f"starting at line {start_line}")
            else:
                if state == "ours":
                    ours.append(current)
                elif state == "base":
                    base.append(current)
                else:
                    theirs.append(current)
            i += 1
        if state != "theirs" or end_line == 0:
            raise GitMergeError(
                f"unterminated conflict region starting at line {start_line}")
        hunks.append(ConflictHunk(
            start_line=start_line,
            ours_label=ours_label,
            ours_lines=ours,
            separator_line=separator_line,
            theirs_label=theirs_label,
            theirs_lines=theirs,
            end_line=end_line,
            base_label=base_label,
            base_lines=base,
        ))
        i += 1
    return hunks


# ---------------------------------------------------------------------------
# merge state
# ---------------------------------------------------------------------------
@dataclass
class ConflictedFile:
    """One unmerged path from the index, with stage blobs and hunks."""

    path: str
    stages: dict[int, dict] = field(default_factory=dict)
    hunks: list[ConflictHunk] = field(default_factory=list)
    has_markers: bool = False

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "stages": {str(k): v for k, v in sorted(self.stages.items())},
            "hunks": [h.to_dict() for h in self.hunks],
            "has_markers": self.has_markers,
        }


@dataclass
class MergeState:
    """Snapshot of the repository's in-progress merge, if any."""

    repo: str
    in_progress: bool
    merge_head: str | None
    head: str | None
    conflicts: list[ConflictedFile] = field(default_factory=list)

    @property
    def conflicted_paths(self) -> list[str]:
        return [c.path for c in self.conflicts]

    def to_dict(self) -> dict:
        return {
            "repo": self.repo,
            "in_progress": self.in_progress,
            "merge_head": self.merge_head,
            "head": self.head,
            "conflicts": [c.to_dict() for c in self.conflicts],
        }


@dataclass
class MergeOutcome:
    """Result of :func:`merge` - honest about clean vs conflicted."""

    status: str  # "clean" | "conflict"
    head_before: str
    head_after: str
    conflicts: list[ConflictedFile] = field(default_factory=list)
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""

    @property
    def clean(self) -> bool:
        return self.status == "clean" and not self.conflicts

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "head_before": self.head_before,
            "head_after": self.head_after,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "returncode": self.returncode,
        }


# ---------------------------------------------------------------------------
# git plumbing
# ---------------------------------------------------------------------------
def _run(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment guard
        raise GitMergeError("git executable not found") from exc
    if check and proc.returncode != 0:
        raise GitMergeError(
            f"git {' '.join(args)} failed: "
            f"{proc.stderr.decode('utf-8', errors='replace').strip()}")
    return proc


def _optional(repo: Path, *args: str) -> str | None:
    proc = _run(repo, *args)
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8").strip() or None


def _resolve_repo(repo: str | Path) -> Path:
    path = Path(repo)
    if not path.is_dir():
        raise GitMergeError(f"not a directory: {path}")
    top = _run(path, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        raise GitMergeError(
            f"not a git repository: {path} "
            f"({top.stderr.decode('utf-8', errors='replace').strip()})")
    return Path(top.stdout.decode("utf-8").strip())


def _status_porcelain(repo: Path) -> list[str]:
    out = _run(repo, "status", "--porcelain=v1", "-z",
               "--untracked-files=all", check=True).stdout
    return [p for p in out.decode("utf-8", errors="surrogateescape").split("\0") if p]


def inspect_merge(repo: str | Path) -> MergeState:
    """Read the real merge state: MERGE_HEAD, HEAD, and unmerged entries."""
    root = _resolve_repo(repo)
    merge_head = _optional(root, "rev-parse", "--verify", "--quiet", "MERGE_HEAD")
    head = _optional(root, "rev-parse", "--verify", "--quiet", "HEAD")
    state = MergeState(repo=str(root), in_progress=merge_head is not None,
                       merge_head=merge_head, head=head)
    if merge_head is None:
        return state

    # Unmerged index entries, stage by stage, with real blob SHAs.
    stages: dict[str, dict[int, dict]] = {}
    entries = _run(root, "ls-files", "-u", "-z", check=True).stdout
    for chunk in entries.decode("utf-8", errors="surrogateescape").split("\0"):
        if not chunk:
            continue
        meta, _, path = chunk.partition("\t")
        parts = meta.split()
        if len(parts) < 3:
            continue
        mode, sha, stage = parts[0], parts[1], parts[2]
        try:
            stage_no = int(stage)
        except ValueError:  # pragma: no cover - defensive
            continue
        stages.setdefault(path, {})[stage_no] = {"mode": mode, "sha": sha}

    for path in sorted(stages):
        target = root / path
        conflicted = ConflictedFile(path=path, stages=stages[path])
        if target.is_file():
            text = target.read_text(encoding="utf-8", errors="surrogateescape")
            conflicted.has_markers = contains_conflict_markers(text)
            conflicted.hunks = parse_conflict_markers(text)
        state.conflicts.append(conflicted)
    return state


# ---------------------------------------------------------------------------
# merge lifecycle
# ---------------------------------------------------------------------------
def merge(repo: str | Path, branch: str, *,
          message: str | None = None,
          allow_unrelated: bool = False) -> MergeOutcome:
    """Run a controlled merge of `branch` into the current HEAD.

    The merge is staged but not committed (``--no-commit``); finish it
    with :func:`complete_merge`. When conflicts occur they are inspected
    and returned with both sides intact - the repository is left in the
    conflicted state for explicit resolution.

    Raises :class:`GitMergeError` when the branch is unknown, the tree
    is dirty (uncommitted work would otherwise be entangled with the
    merge), or histories are unrelated and ``allow_unrelated`` is false.
    """
    root = _resolve_repo(repo)
    if not branch or branch.startswith("-"):
        raise GitMergeError(f"invalid branch name: {branch!r}")
    if _optional(root, "rev-parse", "--verify", "--quiet", f"{branch}^{{commit}}") is None:
        raise GitMergeError(f"unknown branch: {branch!r}")

    dirty = _status_porcelain(root)
    if dirty:
        raise GitMergeError(
            "working tree has uncommitted changes; refusing to merge "
            f"({len(dirty)} path(s) dirty): " + ", ".join(dirty[:5]))

    if not allow_unrelated and _optional(root, "rev-parse", "--verify", "--quiet", "HEAD"):
        base = _run(root, "merge-base", "HEAD", branch)
        if base.returncode != 0:
            raise GitMergeError(
                f"{branch!r} has no common history with HEAD; "
                "pass allow_unrelated=True to merge anyway")

    head_before = _optional(root, "rev-parse", "HEAD") or ""
    args = ["merge", "--no-commit", "--no-ff"]
    if allow_unrelated:
        args.append("--allow-unrelated-histories")
    if message:
        args.extend(["-m", message])
    args.append(branch)
    proc = _run(root, *args)
    stdout = proc.stdout.decode("utf-8", errors="replace")
    stderr = proc.stderr.decode("utf-8", errors="replace")

    state = inspect_merge(root)
    head_after = _optional(root, "rev-parse", "HEAD") or ""
    conflicts = [c for c in state.conflicts]
    # A merge is genuinely clean only if git succeeded and no unmerged
    # entries/markers exist; either signal alone can lie (e.g. a merge
    # stopped by a hook).
    status = "clean" if proc.returncode == 0 and not conflicts else "conflict"
    return MergeOutcome(
        status=status,
        head_before=head_before,
        head_after=head_after,
        conflicts=conflicts,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def write_resolution(repo: str | Path, path: str, content: str) -> str:
    """Write a resolved file and stage it, refusing half-resolved content.

    Any conflict marker left in `content` raises :class:`GitMergeError`
    before the file is touched, so an unresolved file can never be
    staged as a resolution.
    """
    root = _resolve_repo(repo)
    if contains_conflict_markers(content):
        raise GitMergeError(
            f"refusing to stage {path!r}: content still contains conflict markers")
    target = (root / path).resolve()
    if root.resolve() not in target.parents:
        raise GitMergeError(f"refusing to write outside repository: {path!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _run(root, "add", "--", path, check=True)
    return target.as_posix()


def complete_merge(repo: str | Path, message: str | None = None) -> str:
    """Commit the staged merge once it is genuinely resolved.

    Refuses while any unmerged index entry exists or any tracked file
    still carries conflict markers; returns the resulting merge commit
    SHA.
    """
    root = _resolve_repo(repo)
    state = inspect_merge(root)
    if not state.in_progress:
        raise GitMergeError("no merge in progress")
    if state.conflicts:
        raise GitMergeError(
            "unresolved conflicts remain: " + ", ".join(state.conflicted_paths))
    for rel in sorted(_tracked_marker_files(root, state)):
        raise GitMergeError(f"conflict markers still present in {rel}")

    args = ["commit", "--no-edit"]
    if message:
        args = ["commit", "-m", message]
    _run(root, *args, check=True)
    head = _optional(root, "rev-parse", "HEAD")
    if head is None:  # pragma: no cover - defensive
        raise GitMergeError("merge commit was not created")
    return head


def _tracked_marker_files(root: Path, state: MergeState) -> list[str]:
    found: list[str] = []
    candidates = state.conflicted_paths or [
        p for p in _run(root, "diff", "--name-only", "--cached",
                        check=True).stdout.decode("utf-8", errors="surrogateescape").splitlines()
        if p
    ]
    for rel in candidates:
        target = root / rel
        if target.is_file() and contains_conflict_markers(
                target.read_text(encoding="utf-8", errors="surrogateescape")):
            found.append(rel)
    return found


def abort(repo: str | Path) -> str:
    """Restore the pre-merge state, keeping no partial merge results."""
    root = _resolve_repo(repo)
    state = inspect_merge(root)
    if not state.in_progress:
        raise GitMergeError("no merge in progress to abort")
    _run(root, "merge", "--abort", check=True)
    head = _optional(root, "rev-parse", "HEAD") or ""
    return head


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0] if argv else ".")
    state = inspect_merge(root)
    payload = state.to_dict()
    if argv[1:] and argv[1] == "merge":
        if len(argv) < 3:
            print("usage: git_merge.py REPO merge BRANCH", file=sys.stderr)
            return 2
        outcome = merge(root, argv[2])
        payload = outcome.to_dict()
        print(json.dumps(payload, indent=2))
        return 0 if outcome.clean else 1
    print(json.dumps(payload, indent=2))
    return 0 if not state.in_progress else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MARKER_BASE",
    "MARKER_OURS",
    "MARKER_SEPARATOR",
    "MARKER_THEIRS",
    "ConflictHunk",
    "ConflictedFile",
    "GitMergeError",
    "MergeOutcome",
    "MergeState",
    "abort",
    "complete_merge",
    "contains_conflict_markers",
    "inspect_merge",
    "merge",
    "parse_conflict_markers",
    "write_resolution",
]
