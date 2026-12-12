"""Coding specialist agent (APEX-092).

A bounded agent that actually works on a repository: it scans the tree,
proposes exact edits, applies them inside the repo, runs the real test suite,
and keeps a change only when the suite goes from red to green. Every attempt is
snapshotted first, so a failed attempt is reverted byte-for-byte and the
specialist can never leave a half-applied patch behind.

Bounds are hard limits, not hints: at most ``max_attempts`` test runs and at
most ``max_file_edits`` touched files per task, only allow-listed suffixes, and
no path may resolve outside the repository root.
"""
from __future__ import annotations

import difflib
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol, Sequence

from apex.coding.test_runner import TestRunReport, run_pytest
from apex.contracts import utc_now

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "node_modules", "target", "dist", "build", ".venv", "venv",
}
DEFAULT_SUFFIXES = (".py",)


class CodingRefused(PermissionError):
    """Raised when a requested edit would break a hard bound."""


@dataclass(frozen=True)
class Edit:
    """One exact, single-occurrence text replacement."""

    path: str
    old: str
    new: str
    reason: str = ""


@dataclass
class AppliedEdit:
    edit: Edit
    diff: str
    absent_before: bool = False

    def to_dict(self) -> dict:
        return {
            "path": self.edit.path,
            "reason": self.edit.reason,
            "diff": self.diff,
            "absent_before": self.absent_before,
        }


@dataclass
class Attempt:
    """Result of applying one batch of edits and running the suite."""

    number: int
    edits: list[AppliedEdit]
    passed: bool
    exit_code: int | None
    test_output: str = ""
    reverted: bool = False
    refusal: str | None = None

    def to_dict(self) -> dict:
        return {
            "number": self.number,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "reverted": self.reverted,
            "refusal": self.refusal,
            "edits": [e.to_dict() for e in self.edits],
            "test_output": self.test_output[-2000:],
        }


@dataclass
class CodingOutcome:
    """What the specialist achieved overall."""

    ok: bool
    attempts: list[Attempt] = field(default_factory=list)
    accepted: list[AppliedEdit] = field(default_factory=list)
    final_report: TestRunReport | None = None
    files_changed: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def patch(self) -> str:
        return "\n".join(edit.diff for edit in self.accepted)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "accepted": [e.to_dict() for e in self.accepted],
            "attempts": [a.to_dict() for a in self.attempts],
            "files_changed": self.files_changed,
            "notes": self.notes,
            "patch": self.patch,
            "final_report": self.final_report.to_dict() if self.final_report else None,
        }


class Strategy(Protocol):
    def __call__(self, specialist: "CodingSpecialist") -> Iterable[Edit]: ...


def unified_diff_for(path: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=2,
        )
    )


class CodingSpecialist:
    """Reads, edits, and verifies code inside one repository root."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        test_targets: list[str] | None = None,
        max_attempts: int = 3,
        max_file_edits: int = 8,
        allowed_suffixes: Sequence[str] = DEFAULT_SUFFIXES,
        test_timeout: int = 300,
    ) -> None:
        base = Path(root)
        if not base.is_dir():
            raise CodingRefused(f"repository root is not a directory: {base}")
        if max_attempts < 1 or max_file_edits < 1:
            raise CodingRefused("bounds must be at least 1")
        self.root = base.resolve()
        self.test_targets = list(test_targets or [])
        self.max_attempts = max_attempts
        self.max_file_edits = max_file_edits
        self.allowed_suffixes = tuple(allowed_suffixes)
        self.test_timeout = test_timeout
        self._originals: dict[str, str] = {}
        self._file_edits = 0

    # ---------------------------------------------------------------- reading
    def resolve(self, path: str | os.PathLike[str]) -> Path:
        candidate = Path(path)
        absolute = candidate if candidate.is_absolute() else self.root / candidate
        resolved = absolute.resolve(strict=False)
        root_str = str(self.root)
        if not (str(resolved) == root_str or str(resolved).startswith(root_str + os.sep)):
            raise CodingRefused(f"path escapes the repository: {path}")
        return resolved

    def relative(self, path: str | os.PathLike[str]) -> str:
        return self.resolve(path).relative_to(self.root).as_posix()

    def _check_editable(self, path: str) -> Path:
        resolved = self.resolve(path)
        if resolved.suffix not in self.allowed_suffixes:
            raise CodingRefused(f"suffix {resolved.suffix!r} is not editable")
        return resolved

    def scan(self) -> list[str]:
        """Repository-relative source paths, ignoring vendor and VCS trees."""
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for name in sorted(filenames):
                if Path(name).suffix in self.allowed_suffixes:
                    full = Path(dirpath) / name
                    found.append(full.relative_to(self.root).as_posix())
        return found

    def read(self, path: str) -> str:
        """Read exact file text, keeping the file's own line endings."""
        resolved = self.resolve(path)
        with resolved.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def _write(self, path: Path, text: str) -> None:
        """Write text without newline translation so CRLF files stay CRLF."""
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)

    def search(self, needle: str) -> list[tuple[str, int]]:
        """Locate ``needle`` across editable sources as (path, 1-based line)."""
        hits: list[tuple[str, int]] = []
        for rel in self.scan():
            text = self.read(rel)
            if needle in text:
                for index, line in enumerate(text.splitlines(), start=1):
                    if needle in line:
                        hits.append((rel, index))
        return hits

    # ---------------------------------------------------------------- writing
    def _remember(self, path: str) -> str:
        if path not in self._originals:
            self._originals[path] = self.read(path)
        return self._originals[path]

    def editable_edits(self, edits: Iterable[Edit]) -> list[Edit]:
        """Reject the batch before any write when it breaks a hard bound."""
        batch = list(edits)
        touched = {self._check_editable(e.path) for e in batch}
        if len(touched | {self.resolve(p) for p in self._originals}) > self.max_file_edits:
            raise CodingRefused(
                f"edit batch touches more than {self.max_file_edits} files"
            )
        for edit in batch:
            if not edit.old:
                raise CodingRefused("an edit needs a non-empty 'old' anchor")
        return batch

    def apply_edits(self, edits: Iterable[Edit]) -> list[AppliedEdit]:
        """Apply a batch atomically: snapshot first, then write every edit."""
        batch = self.editable_edits(edits)
        applied: list[AppliedEdit] = []
        # Edits on the same file must build on each other, so keep a working
        # copy per path; otherwise the last write would silently drop the rest.
        planned: dict[Path, str] = {}
        working: dict[str, str] = {}
        for edit in batch:
            target = self._check_editable(edit.path)
            rel = self.relative(edit.path)
            before = working.get(rel)
            if before is None:
                before = self._remember(rel)
            count = before.count(edit.old)
            if count != 1:
                raise CodingRefused(
                    f"anchor for {rel} matched {count} times; it must match exactly once"
                )
            after = before.replace(edit.old, edit.new, 1)
            working[rel] = after
            planned[target] = after
            applied.append(AppliedEdit(edit=edit, diff=unified_diff_for(rel, before, after)))

        for target, after in planned.items():
            self._write(target, after)
        self._file_edits = len(self._originals)
        return applied

    def revert_all(self) -> list[str]:
        """Restore every snapshotted file to its original bytes."""
        restored: list[str] = []
        for rel, text in self._originals.items():
            self._write(self.root / rel, text)
            restored.append(rel)
        self._originals.clear()
        self._file_edits = 0
        return restored

    # ---------------------------------------------------------------- testing
    def clear_bytecode_cache(self) -> list[str]:
        """Drop ``__pycache__`` trees inside the repo.

        A fix that keeps a file's size and mtime (very common - swapping one
        operator for another) leaves CPython's ``mtime + size`` .pyc check
        believing a stale module is current, so the suite would report the old
        behaviour. Removing the caches makes every verification run honest.
        """
        removed: list[str] = []
        for dirpath, dirnames, _files in os.walk(self.root):
            for name in list(dirnames):
                if name == "__pycache__":
                    target = Path(dirpath) / name
                    shutil.rmtree(target, ignore_errors=True)
                    removed.append(str(target.relative_to(self.root).as_posix()))
                    dirnames.remove(name)
        return removed

    def run_tests(self) -> TestRunReport:
        self.clear_bytecode_cache()
        return run_pytest(
            self.root,
            targets=self.test_targets or None,
            timeout=self.test_timeout,
        )

    # -------------------------------------------------------------- main loop
    def fix(self, strategies: Sequence[Strategy]) -> CodingOutcome:
        """Escalate through strategies until the real suite passes.

        Attempt *k* applies the union of the edits proposed by strategies
        1..k against a clean baseline: a narrow first hypothesis is tried on
        its own, and each later attempt broadens the patch. A strategy that
        would duplicate an anchor of an earlier one cannot be merged and is
        reported as a refusal instead of being guessed around.
        """
        outcome = CodingOutcome(ok=False)
        accumulated: list[Edit] = []
        for number, strategy in enumerate(strategies, start=1):
            if number > self.max_attempts:
                outcome.notes.append(f"stopped after {self.max_attempts} attempts")
                break
            self.revert_all()
            try:
                edits = list(strategy(self))
                anchors = {(e.path, e.old) for e in accumulated}
                clash = [e for e in edits if (e.path, e.old) in anchors]
                if clash:
                    raise CodingRefused(
                        "strategy repeats an anchor already in the patch: "
                        + ", ".join(sorted({e.path for e in clash}))
                    )
            except CodingRefused as exc:
                outcome.attempts.append(
                    Attempt(number, [], False, None, refusal=str(exc), reverted=True)
                )
                continue
            edits = accumulated + edits
            if not edits:
                outcome.attempts.append(
                    Attempt(number, [], False, None, refusal="strategy produced no edits",
                            reverted=True)
                )
                continue
            try:
                applied = self.apply_edits(edits)
            except CodingRefused as exc:
                outcome.attempts.append(
                    Attempt(number, [], False, None, refusal=str(exc), reverted=True)
                )
                continue

            report = self.run_tests()
            attempt = Attempt(
                number=number,
                edits=applied,
                passed=report.ok,
                exit_code=report.exit_code,
                test_output=report.output_tail,
            )
            outcome.attempts.append(attempt)
            if report.ok:
                outcome.ok = True
                outcome.accepted = list(applied)
                outcome.final_report = report
                outcome.files_changed = sorted({e.edit.path for e in applied})
                outcome.notes.append(f"verified green on attempt {number} at {utc_now()}")
                self._originals.clear()
                return outcome
            reverted = self.revert_all()
            attempt.reverted = bool(reverted)
            accumulated = edits

        self.revert_all()
        outcome.final_report = self.run_tests()
        outcome.notes.append("no strategy produced a green suite; all edits reverted")
        return outcome


def bug_fix_strategy(
    old: str,
    new: str,
    *,
    path: str | None = None,
    needle: str | None = None,
    reason: str = "bug fix",
) -> Callable[[CodingSpecialist], list[Edit]]:
    """Build a strategy that replaces one exact anchor in one file.

    ``needle`` is used to discover which file holds the anchor when ``path`` is
    not known in advance; an ambiguous match is refused rather than guessed.
    """

    def strategy(specialist: CodingSpecialist) -> list[Edit]:
        target = path
        if target is None:
            if needle is None:
                raise CodingRefused("strategy needs a path or a needle")
            hits = specialist.search(needle)
            files = sorted({hit for hit, _line in hits})
            if len(files) != 1:
                raise CodingRefused(f"anchor found in {len(files)} files; refusing to guess")
            target = files[0]
        return [Edit(path=target, old=old, new=new, reason=reason)]

    return strategy


def _self_test() -> None:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "calc.py").write_text(
            "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a * b\n",
            encoding="utf-8",
        )
        (root / "test_calc.py").write_text(
            "from calc import add, mul\n\n\n"
            "def test_add():\n    assert add(2, 3) == 5\n\n\n"
            "def test_mul():\n    assert mul(2, 3) == 6\n",
            encoding="utf-8",
        )
        specialist = CodingSpecialist(root, test_targets=["test_calc.py"], max_attempts=2)
        red = specialist.run_tests()
        assert red.ok is False, "the sample repo must start red"

        outcome = specialist.fix([
            bug_fix_strategy("return a - b", "return a + b", needle="return a - b"),
        ])
        assert outcome.ok is True, outcome.notes
        assert "+    return a + b" in outcome.patch
        assert "calc.py" in outcome.files_changed
        assert subprocess.run(
            [sys.executable, "-c", "import calc; assert calc.add(2, 3) == 5"],
            cwd=root,
        ).returncode == 0

        # A strategy that breaks another test must be fully reverted.
        original = (root / "calc.py").read_text(encoding="utf-8")
        alone = CodingSpecialist(root, test_targets=["test_calc.py"], max_attempts=1)
        bad = alone.fix([bug_fix_strategy("def mul(a, b):", "def mul(a, b):\n    return 0")])
        assert bad.ok is False and bad.attempts[0].reverted is True
        assert (root / "calc.py").read_text(encoding="utf-8") == original

    print("APEX_092_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _self_test()
        return 0
    specialist = CodingSpecialist(args[0])
    report = specialist.run_tests()
    print("tests:", "green" if report.ok else "red", f"exit={report.exit_code}")
    print(report.output_tail[-800:])
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
