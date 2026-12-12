"""APEX-056: structured contextual patch engine.

Parses unified diffs (``---``/``+++``/``@@``) and applies them with
strict context verification: every context and deletion line in a hunk
must exist verbatim in the target file, hunks must be ordered, and a
hunk that cannot be located is rejected before any byte is written.

Supported operations:

* modify an existing file (``--- a/x`` / ``+++ b/x``);
* create a file (``--- /dev/null``);
* delete a file (``+++ /dev/null``);
* ``a/`` and ``b/`` prefixes, hunk section headings, and
  ``\\ No newline at end of file`` markers;
* reverse application (rollback) via ``reverse=True``.

Safety properties enforced by :func:`apply_patch`:

* paths are resolved inside the workspace root and may not escape it;
* all files in a multi-file diff are applied atomically from the caller's
  point of view: every file is validated and rendered in memory before
  the first write, so a rejected hunk leaves the tree untouched;
* writes are atomic (temp file in the same directory + ``os.replace``).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from apex.contracts import ApexError

_HUNK_RE = re.compile(r"^@@ -(?P<os>\d+)(?:,(?P<oc>\d+))? \+(?P<ns>\d+)(?:,(?P<nc>\d+))? @@(?P<section>.*)$")
_DEV_NULL = "/dev/null"
_GIT_META_PREFIXES = ("diff ", "index ", "new file mode ", "deleted file mode ",
                      "old mode ", "new mode ", "similarity index ", "rename ",
                      "copy ", "Binary files ", "GIT binary patch")


class PatchError(ApexError):
    """Raised when a diff is malformed or does not match the target file."""

    def __init__(self, message: str, *, path: str | None = None,
                 hunk: str | None = None, code: str = "PATCH_ERROR"):
        super().__init__(code, message, recoverable=True)
        self.path = path
        self.hunk = hunk

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        where = []
        if self.path:
            where.append(self.path)
        if self.hunk:
            where.append(self.hunk)
        prefix = f"{', '.join(where)}: " if where else ""
        return f"{prefix}{self.message}"


@dataclass(frozen=True)
class Hunk:
    """One ``@@`` block: line counts plus ordered operations."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str
    lines: tuple[tuple[str, str], ...]  # (op, text) with op in " -+"

    @property
    def header(self) -> str:
        return (f"@@ -{self.old_start},{self.old_count} "
                f"+{self.new_start},{self.new_count} @@{self.section}")

    def reversed(self) -> "Hunk":
        flipped = tuple({"+": "-", "-": "+"}.get(op, op) for op, _ in self.lines)
        return Hunk(self.new_start, self.new_count, self.old_start, self.old_count,
                    self.section, tuple(zip(flipped, (text for _, text in self.lines))))

    def old_block(self) -> list[str]:
        """Lines this hunk expects to find in the file (context + deletions)."""
        return [text for op, text in self.lines if op in (" ", "-")]

    def new_block(self) -> list[str]:
        """Lines this hunk produces (context + additions)."""
        return [text for op, text in self.lines if op in (" ", "+")]


@dataclass
class FilePatch:
    """All hunks for a single file pair."""

    old_path: str
    new_path: str
    hunks: list[Hunk] = field(default_factory=list)
    old_no_newline: bool = False
    new_no_newline: bool = False

    @property
    def is_new(self) -> bool:
        return self.old_path == _DEV_NULL

    @property
    def is_delete(self) -> bool:
        return self.new_path == _DEV_NULL

    @property
    def target(self) -> str:
        return self.old_path if self.is_delete else self.new_path


@dataclass
class FilePatchResult:
    path: str
    status: str  # "modified" | "created" | "deleted"
    hunks: int
    offsets: list[int]
    lines_before: int
    lines_after: int
    sha_before: str | None
    sha_after: str | None

    def to_dict(self) -> dict:
        return {"path": self.path, "status": self.status, "hunks": self.hunks,
                "offsets": self.offsets, "lines_before": self.lines_before,
                "lines_after": self.lines_after, "sha_before": self.sha_before,
                "sha_after": self.sha_after}


@dataclass
class PatchResult:
    root: str
    dry_run: bool
    reversed: bool
    files: list[FilePatchResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"root": self.root, "dry_run": self.dry_run, "reversed": self.reversed,
                "files": [f.to_dict() for f in self.files],
                "changed": len(self.files)}


def _strip_prefix(path: str) -> str:
    path = path.strip().split("\t", 1)[0]
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def _parse_hunk_header(line: str, path: str) -> re.Match[str]:
    match = _HUNK_RE.match(line)
    if not match:
        raise PatchError(f"malformed hunk header: {line!r}", path=path, code="PARSE_ERROR")
    return match


def parse_unified_diff(diff_text: str) -> list[FilePatch]:
    """Parse a unified diff into FilePatch objects.

    Raises :class:`PatchError` when a header is malformed, when a hunk's
    declared old/new counts disagree with its body, or when hunks or file
    sections appear out of order.
    """
    raw = diff_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    files: list[FilePatch] = []
    current: FilePatch | None = None
    hunk_lines: list[tuple[str, str]] | None = None
    hunk_meta: tuple[int, int, int, int, str] | None = None
    hunk_header_text = ""
    index = 0

    def close_hunk() -> None:
        nonlocal hunk_lines, hunk_meta, hunk_header_text
        if hunk_lines is None or hunk_meta is None or current is None:
            hunk_lines, hunk_meta, hunk_header_text = None, None, ""
            return
        os_, oc, ns, nc, section = hunk_meta
        old_seen = sum(1 for op, _ in hunk_lines if op in (" ", "-"))
        new_seen = sum(1 for op, _ in hunk_lines if op in (" ", "+"))
        if old_seen != oc or new_seen != nc:
            raise PatchError(
                f"hunk counts say -{oc}/+{nc} but body has -{old_seen}/+{new_seen}",
                path=current.target, hunk=hunk_header_text, code="HUNK_COUNT_ERROR")
        if current.hunks and os_ < current.hunks[-1].old_start:
            raise PatchError("hunks are not ordered by old start line",
                             path=current.target, hunk=hunk_header_text,
                             code="HUNK_ORDER_ERROR")
        current.hunks.append(Hunk(os_, oc, ns, nc, section, tuple(hunk_lines)))
        hunk_lines, hunk_meta, hunk_header_text = None, None, ""

    while index < len(raw):
        line = raw[index]
        if line.startswith("--- ") and index + 1 < len(raw) and raw[index + 1].startswith("+++ "):
            close_hunk()
            old_path = _strip_prefix(line[4:])
            new_path = _strip_prefix(raw[index + 1][4:])
            if old_path != _DEV_NULL and new_path != _DEV_NULL:
                if old_path != new_path:
                    raise PatchError(
                        f"renames are not supported ({old_path} -> {new_path})",
                        path=new_path, code="UNSUPPORTED_DIFF")
            if current is not None and not current.hunks:
                raise PatchError("file section has no hunks", path=current.target,
                                 code="PARSE_ERROR")
            if current is not None and current.target == new_path and files:
                raise PatchError(f"duplicate file section: {new_path}", path=new_path,
                                 code="PARSE_ERROR")
            current = FilePatch(old_path=old_path, new_path=new_path)
            files.append(current)
            index += 2
            continue
        if line.startswith("@@ ") and current is not None:
            close_hunk()
            match = _parse_hunk_header(line, current.target)
            os_ = int(match.group("os"))
            oc = int(match.group("oc")) if match.group("oc") is not None else 1
            ns = int(match.group("ns"))
            nc = int(match.group("nc")) if match.group("nc") is not None else 1
            hunk_meta = (os_, oc, ns, nc, match.group("section"))
            hunk_header_text = line
            hunk_lines = []
            index += 1
            continue
        if hunk_lines is not None:
            if line.startswith("\\"):
                # "\ No newline at end of file" applies to the previous edge.
                if hunk_lines and hunk_lines[-1][0] in ("-", " "):
                    if current is not None:
                        current.old_no_newline = True
                if hunk_lines and hunk_lines[-1][0] in ("+", " "):
                    if current is not None:
                        current.new_no_newline = True
                index += 1
                continue
            if line[:1] in (" ", "-", "+"):
                hunk_lines.append((line[:1], line[1:]))
                index += 1
                continue
            if line == "":
                # Trailing empty line between hunks/files is padding; the
                # hunk itself is closed on the next ``@@`` or ``---``.
                close_hunk()
                index += 1
                continue
            if line.startswith(_GIT_META_PREFIXES):
                # git metadata (diff --git, index, mode lines) between
                # sections: the current hunk is finished.
                close_hunk()
                index += 1
                continue
            raise PatchError(f"unexpected line inside hunk: {line!r}",
                             path=current.target if current else None,
                             code="PARSE_ERROR")
        index += 1

    close_hunk()
    if not files:
        raise PatchError("diff contains no file sections", code="PARSE_ERROR")
    if any(not f.hunks for f in files):
        raise PatchError("file section has no hunks", code="PARSE_ERROR")
    return files


def _locate(lines: list[str], block: list[str], cursor: int, expected: int,
            *, path: str, header: str) -> int:
    """Find `block` verbatim at/after `cursor`, preferring `expected`."""
    if not block:
        if expected > len(lines):
            raise PatchError(
                f"insert position {expected} is past end of file ({len(lines)} lines)",
                path=path, hunk=header, code="CONTEXT_MISMATCH")
        return expected
    limit = len(lines) - len(block)
    if 0 <= expected <= limit and lines[expected:expected + len(block)] == block:
        return expected
    for start in range(max(cursor, 0), limit + 1):
        if lines[start:start + len(block)] == block:
            return start
    wanted = "\n".join(block[:3]) + ("..." if len(block) > 3 else "")
    raise PatchError(
        f"hunk context not found in file (expected at line {expected + 1}):\n{wanted}",
        path=path, hunk=header, code="CONTEXT_MISMATCH")


def apply_hunks(original: list[str], hunks: list[Hunk], *, path: str = "<memory>",
                reverse: bool = False) -> tuple[list[str], list[int]]:
    """Apply ordered hunks to `original`, returning (new_lines, offsets)."""
    lines = list(original)
    offsets: list[int] = []
    cursor = 0
    for hunk in hunks:
        active = hunk.reversed() if reverse else hunk
        expected = max(active.old_start - 1, 0)
        block = active.old_block()
        position = _locate(lines, block, cursor, expected, path=path, header=active.header)
        offsets.append(position - expected)
        produced = active.new_block()
        lines[position:position + len(block)] = produced
        cursor = position + len(produced)
    return lines, offsets


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve(root: Path, rel: str) -> Path:
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        raise PatchError(f"path escapes workspace root: {rel}", path=rel,
                         code="PATH_ESCAPE") from None
    return candidate


def _read_text(path: Path, rel: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise PatchError(f"target file does not exist: {rel}", path=rel,
                         code="MISSING_FILE") from None
    except UnicodeDecodeError:
        raise PatchError(f"target file is not valid UTF-8: {rel}", path=rel,
                         code="ENCODING_ERROR") from None


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".patch-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def apply_patch(root: str | Path, diff_text: str, *, dry_run: bool = False,
                reverse: bool = False) -> PatchResult:
    """Validate and apply `diff_text` under `root`.

    Nothing is written unless every file and hunk in the diff validates;
    with ``dry_run=True`` the rendered result is discarded entirely.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise PatchError(f"workspace root is not a directory: {root}", path=str(root),
                         code="BAD_ROOT")
    parsed = parse_unified_diff(diff_text)
    result = PatchResult(root=str(root_path), dry_run=dry_run, reversed=reverse)
    pending: list[tuple[Path, str]] = []
    removals: list[Path] = []
    seen: set[str] = set()

    for file_patch in parsed:
        rel = file_patch.target
        if rel in seen:
            raise PatchError(f"file appears twice in diff: {rel}", path=rel,
                             code="DUPLICATE_FILE")
        seen.add(rel)
        target = _resolve(root_path, rel)

        before = "" if file_patch.is_new else _read_text(target, rel)
        before_lines = before.splitlines()
        after_lines, offsets = apply_hunks(before_lines, file_patch.hunks, path=rel,
                                           reverse=reverse)

        if file_patch.is_delete and not reverse:
            after = ""
            status = "deleted"
        elif file_patch.is_new and not reverse:
            status = "created"
            after = "\n".join(after_lines)
            after += "" if file_patch.new_no_newline else "\n"
        else:
            status = "modified"
            after = "\n".join(after_lines)
            if before_lines and not file_patch.new_no_newline:
                after += "\n"
            elif not before_lines and after_lines:
                after += "" if file_patch.new_no_newline else "\n"
            if file_patch.is_new and reverse:
                status = "deleted"
            elif file_patch.is_delete and reverse:
                status = "created"

        entry = FilePatchResult(
            path=rel, status=status, hunks=len(file_patch.hunks), offsets=offsets,
            lines_before=len(before_lines), lines_after=len(after_lines),
            sha_before=None if file_patch.is_new and not reverse else _sha(before),
            sha_after=None if status == "deleted" else _sha(after))
        result.files.append(entry)

        if status == "deleted":
            removals.append(target)
        else:
            pending.append((target, after))

    if not dry_run:
        for target, text in pending:
            _write_atomic(target, text)
        for target in removals:
            try:
                target.unlink()
            except FileNotFoundError:
                pass
    return result


def _default_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse and apply a unified diff with strict context checks.")
    parser.add_argument("diff", help="path to a unified diff file ('-' for stdin)")
    parser.add_argument("--root", default=str(_default_root()), help="workspace root to patch")
    parser.add_argument("--dry-run", action="store_true", help="validate without writing")
    parser.add_argument("--reverse", action="store_true", help="apply the diff backwards (rollback)")
    args = parser.parse_args(argv)

    if args.diff == "-":
        diff_text = sys.stdin.read()
    else:
        diff_text = Path(args.diff).read_text(encoding="utf-8")

    try:
        result = apply_patch(args.root, diff_text, dry_run=args.dry_run, reverse=args.reverse)
    except PatchError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 1

    verb = "would apply" if args.dry_run else "applied"
    for entry in result.files:
        offsets = ",".join(str(o) for o in entry.offsets) or "0"
        print(f"{verb} {entry.status:<8} {entry.path} "
              f"({entry.hunks} hunks, offset {offsets}, "
              f"{entry.lines_before}->{entry.lines_after} lines)")
    print(f"APEX056_PATCH_ENGINE_OK {len(result.files)} file(s)")
    return 0


__all__ = [
    "FilePatch",
    "FilePatchResult",
    "Hunk",
    "PatchError",
    "PatchResult",
    "apply_hunks",
    "apply_patch",
    "main",
    "parse_unified_diff",
]


if __name__ == "__main__":
    raise SystemExit(main())
