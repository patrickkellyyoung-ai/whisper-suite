"""Built-in Git MCP bridge helper for Whisper APEX v2.0 Studio (APEX2-051-R2).

Gives the Studio a safe, read-only path into a local git repository through an
MCP-style bridge:

  * ``validate_ref`` rejects refs that could be read as options or traversals.
  * ``build_git_argv`` produces an argv list for an allow-listed read-only
    subcommand (never a shell string), with ``-C <repo>`` pinned first.
  * ``parse_status_porcelain_z`` parses ``git status --porcelain=v1 -z`` output,
    including rename/copy records whose original path follows as its own field.
  * ``parse_log`` parses output produced with ``LOG_FORMAT``.
  * ``GitMCPHelper.status`` / ``log`` run the argv through an injectable runner.

Only read-only subcommands are allowed; write operations are not exposed here.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

ALLOWED_SUBCOMMANDS = frozenset({"status", "log", "diff", "branch", "show", "rev-parse"})
LOG_FORMAT = "%H%x1f%an%x1f%ad%x1f%s"
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")


class GitBridgeError(Exception):
    """Raised for rejected subcommands, bad refs, missing repos, or failed git runs."""


@dataclass(frozen=True)
class StatusEntry:
    index: str      # X column: staged state
    worktree: str   # Y column: unstaged state
    path: str
    orig_path: Optional[str] = None

    @property
    def is_untracked(self) -> bool:
        return self.index == "?" and self.worktree == "?"

    @property
    def is_conflicted(self) -> bool:
        pairs = {self.index + self.worktree}
        return bool(pairs & {"DD", "AU", "UD", "UA", "DU", "AA", "UU"})


@dataclass(frozen=True)
class LogEntry:
    commit: str
    author: str
    date: str
    subject: str


def validate_ref(ref: str) -> str:
    if not isinstance(ref, str) or not _REF_RE.match(ref):
        raise GitBridgeError(f"invalid ref: {ref!r}")
    if ".." in ref or ref.endswith("/") or ref.endswith(".lock"):
        raise GitBridgeError(f"invalid ref: {ref!r}")
    return ref


def build_git_argv(repo: str, subcommand: str, args: Sequence[str] = ()) -> List[str]:
    if subcommand not in ALLOWED_SUBCOMMANDS:
        raise GitBridgeError(f"subcommand not allowed: {subcommand!r}")
    repo_path = Path(repo)
    if not repo_path.is_dir():
        raise GitBridgeError(f"repository directory does not exist: {repo}")
    for a in args:
        if not isinstance(a, str):
            raise GitBridgeError("arguments must be strings")
        if a.startswith("-") and not _is_safe_flag(subcommand, a):
            raise GitBridgeError(f"flag not allowed for {subcommand}: {a!r}")
    return ["git", "-C", str(repo_path), subcommand, *args]


_LOG_COUNT_RE = re.compile(r"^-n\d{1,3}$")
_LOG_PRETTY_RE = re.compile(r"^--pretty=format:[%A-Za-z0-9 _:<>@.\-x]+$")


def _is_safe_flag(subcommand: str, flag: str) -> bool:
    if flag in _SAFE_FLAGS.get(subcommand, frozenset()):
        return True
    if subcommand == "log" and (_LOG_COUNT_RE.match(flag) or _LOG_PRETTY_RE.match(flag)):
        return True
    return False


_SAFE_FLAGS = {
    "status": frozenset({"--porcelain=v1", "-z", "--branch", "--untracked-files=normal"}),
    "log": frozenset({"-n", "--no-color", "--oneline"}),
    "diff": frozenset({"--stat", "--no-color", "--name-only", "--cached"}),
    "branch": frozenset({"--show-current", "--list", "--no-color"}),
    "show": frozenset({"--no-patch", "--no-color"}),
    "rev-parse": frozenset({"--is-inside-work-tree", "--show-toplevel", "--abbrev-ref"}),
}


def parse_status_porcelain_z(output: bytes) -> List[StatusEntry]:
    """Parse ``git status --porcelain=v1 -z`` output."""
    if not output:
        return []
    fields = output.decode("utf-8", errors="replace").split("\x00")
    if fields and fields[-1] == "":
        fields.pop()
    entries: List[StatusEntry] = []
    i = 0
    while i < len(fields):
        rec = fields[i]
        i += 1
        if len(rec) < 4 or rec[2] != " ":
            raise GitBridgeError(f"malformed porcelain record: {rec!r}")
        x, y, path = rec[0], rec[1], rec[3:]
        orig: Optional[str] = None
        if x in "RC" or y in "RC":
            if i >= len(fields):
                raise GitBridgeError("rename/copy record missing original path")
            orig = fields[i]
            i += 1
        entries.append(StatusEntry(index=x, worktree=y, path=path, orig_path=orig))
    return entries


def parse_log(text: str) -> List[LogEntry]:
    entries: List[LogEntry] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\x1f")
        if len(parts) != 4:
            raise GitBridgeError(f"malformed log line: {line!r}")
        entries.append(LogEntry(*parts))
    return entries


Runner = Callable[[List[str]], bytes]


def _default_runner(argv: List[str]) -> bytes:
    proc = subprocess.run(argv, capture_output=True, check=False, timeout=60)
    if proc.returncode != 0:
        raise GitBridgeError(f"git failed ({proc.returncode}): {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout


class GitMCPHelper:
    def __init__(self, repo: str, runner: Optional[Runner] = None) -> None:
        self._repo = repo
        self._runner = runner or _default_runner

    def status(self) -> List[StatusEntry]:
        argv = build_git_argv(self._repo, "status", ["--porcelain=v1", "-z", "--untracked-files=normal"])
        return parse_status_porcelain_z(self._runner(argv))

    def log(self, max_count: int = 10, ref: Optional[str] = None) -> List[LogEntry]:
        if not isinstance(max_count, int) or not (1 <= max_count <= 500):
            raise GitBridgeError("max_count must be an integer between 1 and 500")
        args = [f"-n{max_count}", f"--pretty=format:{LOG_FORMAT}"]
        if ref is not None:
            args.append(validate_ref(ref))
        argv = build_git_argv(self._repo, "log", args)
        return parse_log(self._runner(argv).decode("utf-8", errors="replace"))


def main() -> int:
    fake = b" M src/a.py\x00R  new name.txt\x00old name.txt\x00?? notes.md\x00"
    entries = parse_status_porcelain_z(fake)
    assert [e.path for e in entries] == ["src/a.py", "new name.txt", "notes.md"]
    assert entries[1].orig_path == "old name.txt"
    assert entries[2].is_untracked
    print("git_mcp_helper self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
