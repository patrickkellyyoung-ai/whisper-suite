"""Verify a candidate fix in a throwaway sandbox before touching the tree.

An auto-fixer can produce a plausible-looking patch that still breaks the
build.  Applying it "to see if it works" is exactly the wrong move, because a
failed run leaves the working tree modified.  This module inverts the order:

1. copy the project into a temporary sandbox,
2. apply the candidate edits **there**,
3. run the test command in the sandbox,
4. only when that command succeeds, apply the same edits to the real tree,
   keeping timestamped backups of the files that change.

If any step fails, the real tree was never touched.

Candidate edits are expressed either as whole-file rewrites
(``{path: new_text}``) or as a unified diff (:func:`apply_unified_diff`), which
is what an LLM usually returns.

Example
-------
>>> result = FixVerifier("/project", ["python", "-m", "pytest", "-q"]).verify(
...     {"src/app.py": "print('fixed')\n"})
>>> result.ok                      # tests passed inside the sandbox
True
>>> result.applied                 # verification alone changes nothing
False
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "PASS_TOKEN",
    "PatchError",
    "FixVerificationError",
    "FileChange",
    "VerificationResult",
    "FixVerifier",
    "apply_unified_diff",
]

PASS_TOKEN = "WHISP-383 PASS"

DEFAULT_IGNORES = (
    ".git", "target", "__pycache__", ".pytest_cache", "node_modules",
    ".venv", "venv", "dist", "build", ".mypy_cache", ".ruff_cache",
)
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(ValueError):
    """Raised when an edit cannot be applied safely or cleanly."""


class FixVerificationError(RuntimeError):
    """Raised when an apply request is rejected."""


@dataclass(frozen=True)
class FileChange:
    """One file's new content, validated against the project root."""

    relative_path: str
    text: str
    is_new: bool = False

    @property
    def bytes(self) -> int:
        return len(self.text.encode("utf-8"))


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of a sandbox verification and/or apply."""

    ok: bool
    applied: bool
    returncode: int
    output: str
    duration_s: float
    reason: str = ""
    changed_files: Tuple[str, ...] = ()
    sandbox: Optional[str] = None
    backups: Mapping[str, str] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return not self.ok

    def summary(self) -> str:
        state = "applied" if self.applied else "not applied"
        verdict = "passed" if self.ok else "failed"
        return (f"{verdict} in {self.duration_s:.2f}s ({state}); "
                f"files={list(self.changed_files)}; {self.reason}".rstrip("; "))


# ------------------------------------------------------------------ diffs
def _parse_hunk_header(line: str) -> Tuple[int, int, int, int]:
    match = _HUNK_RE.match(line.strip())
    if not match:
        raise PatchError(f"malformed hunk header: {line!r}")
    old_start = int(match.group(1))
    old_len = int(match.group(2) or 1)
    new_start = int(match.group(3))
    new_len = int(match.group(4) or 1)
    return old_start, old_len, new_start, new_len


def apply_unified_diff(original: str, diff: str) -> str:
    """Apply a unified diff to ``original`` and return the patched text.

    Only the hunks are used, so hand-written ``---``/``+++`` headers with
    arbitrary names are fine.  Context lines must match exactly; a mismatch
    raises :class:`PatchError` instead of guessing an offset.
    """
    old_lines = original.splitlines(keepends=True)
    out: List[str] = []
    cursor = 0
    hunks = 0
    index = 0
    lines = diff.splitlines(keepends=True)
    while index < len(lines):
        line = lines[index]
        if not line.startswith("@@"):
            index += 1
            continue
        old_start, old_len, _new_start, _new_len = _parse_hunk_header(line)
        target = old_start - 1 if old_len else old_start
        if target < cursor or target > len(old_lines):
            raise PatchError(f"hunk starts outside the file at line {old_start}")
        while cursor < target:
            out.append(old_lines[cursor])
            cursor += 1
        index += 1
        consumed = 0
        while index < len(lines) and not lines[index].startswith("@@"):
            body = lines[index]
            marker = body[:1]
            if marker == " " or body.rstrip("\r\n") == "":
                # Context lines carry a single leading marker space.
                wanted = body[1:] if marker == " " else body
                expected = old_lines[cursor] if cursor < len(old_lines) else None
                if expected is None or expected.rstrip("\r\n") != wanted.rstrip("\r\n"):
                    raise PatchError(
                        f"context mismatch near line {cursor + 1}: {body!r}"
                    )
                out.append(expected)
                cursor += 1
                consumed += 1
            elif marker == "-":
                wanted = body[1:]
                expected = old_lines[cursor] if cursor < len(old_lines) else None
                if expected is None or expected.rstrip("\r\n") != wanted.rstrip("\r\n"):
                    raise PatchError(
                        f"removal mismatch near line {cursor + 1}: {body!r}"
                    )
                cursor += 1
                consumed += 1
            elif marker == "+":
                out.append(body[1:])
            elif marker == "\\":  # "No newline at end of file"
                pass
            else:
                break
            index += 1
        if old_len and consumed != old_len:
            raise PatchError(
                f"hunk expected {old_len} source lines, consumed {consumed}"
            )
        hunks += 1
    if hunks == 0:
        raise PatchError("diff contains no hunks")
    while cursor < len(old_lines):
        out.append(old_lines[cursor])
        cursor += 1
    return "".join(out)


# ------------------------------------------------------------------ verifier
class FixVerifier:
    """Sandbox-and-verify driver for candidate fixes.

    Parameters
    ----------
    root:
        Project directory the fix targets.
    test_command:
        Shell-free argv list, or a string run through the shell.
    timeout:
        Seconds allowed for the test command in the sandbox.
    ignore:
        Directory/file name patterns excluded from the sandbox copy.
    runner:
        Optional replacement for the subprocess call, taking
        ``(argv, cwd, timeout)`` and returning ``(returncode, output)``.  It
        lets the fix loop be tested without spawning processes.
    """

    def __init__(
        self,
        root: Path | str,
        test_command: Sequence[str] | str,
        *,
        timeout: float = 120.0,
        ignore: Iterable[str] = DEFAULT_IGNORES,
        runner: Optional[Callable[[Sequence[str] | str, Path, float], Tuple[int, str]]] = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"not a directory: {self.root}")
        if isinstance(test_command, str):
            if not test_command.strip():
                raise ValueError("test_command must not be empty")
        elif not list(test_command):
            raise ValueError("test_command must not be empty")
        self.test_command = test_command
        self.timeout = float(timeout)
        self.ignore = tuple(ignore)
        self.runner = runner

    # -- path safety -------------------------------------------------------
    def _resolve(self, path: Path | str) -> Tuple[Path, str]:
        candidate = Path(path)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (self.root / candidate).resolve()
        try:
            relative = resolved.relative_to(self.root)
        except ValueError as exc:
            raise PatchError(f"path escapes the project root: {path}") from exc
        if relative.parts and relative.parts[0] in self.ignore:
            raise PatchError(f"refusing to modify ignored path: {relative}")
        return resolved, relative.as_posix()

    def prepare(
        self,
        changes: Mapping[str, str] | Sequence[FileChange],
        *,
        allow_new_files: bool = False,
    ) -> List[FileChange]:
        """Validate edits and turn them into :class:`FileChange` objects.

        Nothing is written; every path and precondition is checked up front so
        a batch is either fully applicable or rejected wholesale.
        """
        prepared: List[FileChange] = []
        if isinstance(changes, Mapping):
            items = [(str(path), text) for path, text in changes.items()]
        else:
            items = [(change.relative_path, change.text) for change in changes]
        seen = set()
        for raw_path, text in items:
            if not isinstance(text, str):
                raise PatchError(f"edit for {raw_path!r} must be text")
            resolved, relative = self._resolve(raw_path)
            if relative in seen:
                raise PatchError(f"duplicate edit for {relative}")
            seen.add(relative)
            exists = resolved.exists()
            if not exists and not allow_new_files:
                raise PatchError(f"file does not exist: {relative}")
            if exists and resolved.is_dir():
                raise PatchError(f"path is a directory: {relative}")
            if exists:
                try:
                    resolved.read_text(encoding="utf-8")
                except UnicodeDecodeError as exc:
                    raise PatchError(f"not a utf-8 text file: {relative}") from exc
            prepared.append(FileChange(relative, text, is_new=not exists))
        return prepared

    # -- sandbox -----------------------------------------------------------
    def _copy_tree(self, destination: Path) -> None:
        def ignore(directory: str, names: List[str]) -> set:
            return {name for name in names
                    if any(fnmatch.fnmatch(name, pattern) for pattern in self.ignore)}

        shutil.copytree(self.root, destination, ignore=ignore, dirs_exist_ok=True)

    def _write_changes(self, target: Path, changes: Sequence[FileChange]) -> None:
        for change in changes:
            path = target / change.relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(change.text, encoding="utf-8")

    def _run(self, cwd: Path) -> Tuple[int, str]:
        if self.runner is not None:
            return self.runner(self.test_command, cwd, self.timeout)
        argv = self.test_command
        try:
            completed = subprocess.run(
                argv,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                shell=isinstance(argv, str),
            )
        except subprocess.TimeoutExpired as exc:
            partial = (exc.stdout or "") + (exc.stderr or "")
            if isinstance(partial, bytes):  # pragma: no cover - platform detail
                partial = partial.decode("utf-8", "replace")
            return 124, f"{partial}\nfix_verifier: timed out after {self.timeout}s"
        except FileNotFoundError as exc:
            return 127, f"fix_verifier: command not found: {exc}"
        return completed.returncode, (completed.stdout or "") + (completed.stderr or "")

    # -- public API --------------------------------------------------------
    def verify(
        self,
        changes: Mapping[str, str] | Sequence[FileChange],
        *,
        allow_new_files: bool = False,
        keep_sandbox: bool = False,
    ) -> VerificationResult:
        """Run the test command against the edits inside a temporary copy."""
        prepared = self.prepare(changes, allow_new_files=allow_new_files)
        if not prepared:
            raise FixVerificationError("no changes to verify")
        started = time.time()
        sandbox = Path(tempfile.mkdtemp(prefix="whisper-fix-"))
        try:
            self._copy_tree(sandbox)
            self._write_changes(sandbox, prepared)
            returncode, output = self._run(sandbox)
            elapsed = time.time() - started
            ok = returncode == 0
            reason = ("tests passed in sandbox" if ok
                      else f"tests failed in sandbox (exit {returncode})")
            return VerificationResult(
                ok=ok,
                applied=False,
                returncode=returncode,
                output=output,
                duration_s=elapsed,
                reason=reason,
                changed_files=tuple(change.relative_path for change in prepared),
                sandbox=str(sandbox) if keep_sandbox else None,
            )
        finally:
            if not keep_sandbox:
                shutil.rmtree(sandbox, ignore_errors=True)

    def apply_verified(
        self,
        changes: Mapping[str, str] | Sequence[FileChange],
        *,
        allow_new_files: bool = False,
        backup_dir: Optional[Path | str] = None,
    ) -> VerificationResult:
        """Verify in a sandbox, then land the edits only if that passed."""
        result = self.verify(changes, allow_new_files=allow_new_files)
        if not result.ok:
            return result
        prepared = self.prepare(changes, allow_new_files=allow_new_files)
        backups = self._apply(prepared, backup_dir=backup_dir)
        return VerificationResult(
            ok=True,
            applied=True,
            returncode=result.returncode,
            output=result.output,
            duration_s=result.duration_s,
            reason="verified and applied",
            changed_files=result.changed_files,
            sandbox=result.sandbox,
            backups=backups,
        )

    def _apply(
        self,
        changes: Sequence[FileChange],
        *,
        backup_dir: Optional[Path | str] = None,
    ) -> Dict[str, str]:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = (Path(backup_dir).resolve() if backup_dir is not None
                else self.root / ".fix_backups" / stamp)
        backups: Dict[str, str] = {}
        for change in changes:
            target = self.root / change.relative_path
            if not change.is_new and target.exists():
                stored = base / change.relative_path
                stored.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, stored)
                backups[change.relative_path] = str(stored)
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, tmp_name = tempfile.mkstemp(
                prefix=".fix-", suffix=".tmp", dir=str(target.parent)
            )
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(change.text)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_name, target)
        return backups

    def revert(self, result: VerificationResult) -> List[str]:
        """Restore the backups recorded by an applied result."""
        if not result.applied:
            raise FixVerificationError("nothing was applied by this result")
        restored: List[str] = []
        for relative, stored in result.backups.items():
            target = self.root / relative
            shutil.copy2(stored, target)
            restored.append(relative)
        return restored

    def propose_diff(self, path: Path | str, diff: str) -> FileChange:
        """Turn a unified diff for ``path`` into a ready-to-verify change."""
        resolved, relative = self._resolve(path)
        if not resolved.exists():
            raise PatchError(f"file does not exist: {relative}")
        patched = apply_unified_diff(resolved.read_text(encoding="utf-8"), diff)
        return FileChange(relative, patched)


def guarded_apply(
    root: Path | str,
    changes: Mapping[str, str] | Sequence[FileChange],
    test_command: Sequence[str] | str,
    **kwargs: Any,
) -> VerificationResult:
    """Convenience wrapper: verify then apply, returning the combined result."""
    verifier = FixVerifier(root, test_command, **kwargs)
    return verifier.apply_verified(changes)


def main(argv: Optional[List[str]] = None) -> int:
    """Demo: a fix that passes, and a fix that is refused."""
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        (root / "calculator.py").write_text(
            "def add(a, b):\n    return a * b\n", encoding="utf-8"
        )
        (root / "test_calc.py").write_text(
            "from calculator import add\n\n"
            "def test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8"
        )
        command = [sys.executable, "-m", "pytest", "-q", "test_calc.py"]
        verifier = FixVerifier(root, command, timeout=120)

        broken = {"calculator.py": "def add(a, b):\n    return a - b\n"}
        refused = verifier.apply_verified(broken)
        print("broken fix:", refused.summary())
        print("original untouched:",
              "a * b" in (root / "calculator.py").read_text(encoding="utf-8"))

        diff = (
            "@@ -1,2 +1,2 @@\n"
            " def add(a, b):\n"
            "-    return a * b\n"
            "+    return a + b\n"
        )
        fixed = verifier.propose_diff("calculator.py", diff)
        accepted = verifier.apply_verified([fixed])
        print("good fix:", accepted.summary())
        print("tree now:", (root / "calculator.py").read_text(encoding="utf-8").strip().replace("\n", " | "))
        print("backups:", sorted(accepted.backups))

        assert refused.ok is False and refused.applied is False
        assert accepted.ok is True and accepted.applied is True
        assert "a + b" in (root / "calculator.py").read_text(encoding="utf-8")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
