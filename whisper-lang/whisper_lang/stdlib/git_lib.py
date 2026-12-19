"""Read-only, argv-based Git repository queries for trusted local .wh scripts."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib.os_lib import run_capture


class GitError(RuntimeError):
    def __init__(self, message: str, *, exit_code: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class StatusEntry:
    index: str
    worktree: str
    path: str
    original_path: str | None = None


@dataclass(frozen=True)
class Commit:
    oid: str
    author: str
    authored_at: str
    subject: str


def _decode(value: bytes) -> str:
    return value.decode("utf-8", errors="surrogateescape")


def _text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError(f"{label} must be a non-empty string without NUL")
    return value


class Repository:
    def __init__(self, path: str | Path, *, timeout_s: float = 10):
        self.path = Path(path).resolve(strict=True)
        if not self.path.is_dir():
            raise ValueError("Repository path must be a directory")
        self.timeout_s = timeout_s
        root = self._run(["rev-parse", "--show-toplevel"])
        self.root = Path(_decode(root).rstrip("\r\n"))

    def _run(self, arguments: Sequence[str], *, allowed: tuple[int, ...] = (0,)) -> bytes:
        result = run_capture(
            ["git", "--no-pager", "-c", "core.quotepath=false", "-C", str(self.path), *arguments],
            env={"GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"},
            timeout_s=self.timeout_s,
        )
        if result.exit_code not in allowed:
            raise GitError(_decode(result.stderr).strip() or f"Git failed with exit {result.exit_code}",
                           exit_code=result.exit_code)
        return result.stdout

    def branch(self) -> str | None:
        """Return the symbolic branch, or None for a detached HEAD."""
        value = self._run(["symbolic-ref", "--quiet", "--short", "HEAD"], allowed=(0, 1))
        return _decode(value).rstrip("\r\n") or None

    def status(self, *, include_untracked: bool = True) -> list[StatusEntry]:
        if type(include_untracked) is not bool:
            raise ValueError("include_untracked must be boolean")
        output = self._run(["status", "--porcelain=v1", "-z",
                            "--untracked-files=" + ("all" if include_untracked else "no")])
        parts = output.split(b"\0")
        entries = []
        index = 0
        while index < len(parts) and parts[index]:
            record = parts[index]
            index += 1
            if len(record) < 4 or record[2:3] != b" ":
                raise GitError("Malformed Git porcelain status")
            x, y = chr(record[0]), chr(record[1])
            original = None
            if x in "RC" or y in "RC":
                if index >= len(parts) or not parts[index]:
                    raise GitError("Truncated Git rename/copy status")
                original = _decode(parts[index])
                index += 1
            entries.append(StatusEntry(x, y, _decode(record[3:]), original))
        return entries

    def log(self, limit: int = 10) -> list[Commit]:
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("limit must be an integer from 1 through 1000")
        # A newly initialized, valid repository has no HEAD and no commits.
        exists = self._run(["rev-parse", "--verify", "--quiet", "HEAD"], allowed=(0, 1))
        if not exists:
            return []
        fields = self._run(["log", f"-{limit}", "--format=%H%x00%an%x00%aI%x00%s", "-z"]).split(b"\0")
        if fields[-1:] == [b""]:
            fields.pop()
        if len(fields) % 4:
            raise GitError("Malformed Git commit log")
        return [Commit(*(_decode(value) for value in fields[index:index + 4]))
                for index in range(0, len(fields), 4)]

    def diff(self, revision: str | None = None, *, staged: bool = False,
             paths: Sequence[str] = ()) -> str:
        if type(staged) is not bool:
            raise ValueError("staged must be boolean")
        if isinstance(paths, (str, bytes)) or not isinstance(paths, Sequence):
            raise ValueError("paths must be an explicit sequence")
        path_args = []
        for path in paths:
            value = _text(path, "path")
            # Disable Git pathspec magic; callers provide literal repository-relative paths.
            if Path(value).is_absolute() or ".." in value.replace("\\", "/").split("/"):
                raise ValueError("diff paths must remain inside the repository")
            path_args.append(":(literal)" + value)
        arguments = ["diff", "--no-ext-diff", "--no-textconv", "--no-color"]
        if staged:
            arguments.append("--cached")
        if revision is not None:
            value = _text(revision, "revision")
            oid = self._run(["rev-parse", "--verify", "--end-of-options", value + "^{commit}"])
            arguments.append(_decode(oid).strip())
        arguments += ["--", *path_args]
        return _decode(self._run(arguments))


EXPORTS = {"Repository": Repository, "StatusEntry": StatusEntry, "Commit": Commit, "GitError": GitError}


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_333_git.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-333 PASS: real Git branch, status, log and safe literal-path diffs")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
