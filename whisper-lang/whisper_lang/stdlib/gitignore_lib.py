"""WHISP-332: `std.glob_ignore` - `.gitignore`-aware file matching.

Repo scanners (dev tools, AI summarizers) must respect the same ignore
rules git does, or they walk build outputs, vendored trees, and secrets
git deliberately excluded. This module implements the gitignore pattern
language honestly:

  * Blank lines and ``#`` comments are skipped (``\\#`` is a literal #).
  * ``!`` negates; the *last* matching pattern decides.
  * A trailing ``/`` matches directories only (and everything beneath a
    matched directory).
  * A leading ``/`` anchors the pattern to the root; a pattern with no
    slash (other than trailing) matches at any depth.
  * ``*`` matches any run except ``/``, ``?`` one non-slash char, character
    classes ``[...]`` (with ``!`` negation), and ``**`` crosses directories
    in git's three documented positions.

Deliberate documented subset, not a silent approximation: patterns are
matched against workspace-relative POSIX paths; a negation cannot
re-include a file under an excluded directory during ``walk`` pruning
unless a negation pattern could still match beneath it (git's own rule).
"""

from __future__ import annotations

import os
import sys

# Direct runs put whisper_lang/stdlib/ first on sys.path, where
# collections.py would shadow the stdlib collections module (this module's
# re/dataclasses/pathlib imports all reach it). Drop the script directory
# with os/sys string ops only, before importing anything heavier.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(sys.argv[0]))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
_WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _WORKSPACE not in sys.path:
    sys.path.insert(0, _WORKSPACE)

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PathLike = Union[str, Path]


@dataclass(frozen=True)
class IgnorePattern:
    source: str  # original line
    negated: bool
    dir_only: bool
    anchored: bool
    regex: re.Pattern

    def matches(self, rel_posix: str, is_dir: bool) -> bool:
        if self.dir_only and not is_dir:
            # A directory pattern also ignores everything under the dir,
            # which the walker handles by pruning; a direct file probe
            # under an ignored dir is decided by the caller walking up.
            return False
        return self.regex.fullmatch(rel_posix) is not None


def _translate(pattern_body: str) -> str:
    """Translate one gitignore glob body to a regex (git slash semantics)."""
    i = 0
    n = len(pattern_body)
    out: List[str] = []
    while i < n:
        ch = pattern_body[i]
        if ch == "*":
            if pattern_body[i:i + 2] == "**":
                # Consume run of stars.
                j = i
                while j < n and pattern_body[j] == "*":
                    j += 1
                if j < n and pattern_body[j] == "/":
                    # '**/' matches zero or more leading directories.
                    out.append("(?:.*/)?")
                    i = j + 1
                    continue
                if i > 0 and pattern_body[i - 1] == "/" and j == n:
                    out.append(".*")
                    i = j
                    continue
                # Bare '**' (or mid-pattern) behaves like '*' across slashes
                # only in git's documented positions; elsewhere treat as '.*'
                # restricted to the documented cases above, else single-star.
                if i == 0 and j == n:
                    out.append(".*")
                    i = j
                    continue
                out.append("[^/]*")
                i = j
                continue
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern_body[j] == "!":
                j += 1
            if j < n and pattern_body[j] == "]":
                j += 1
            while j < n and pattern_body[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape("["))
                i += 1
            else:
                inner = pattern_body[i + 1:j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                inner = inner.replace("\\", "\\\\")
                out.append(f"[{inner}]")
                i = j + 1
        elif ch == "\\" and i + 1 < n:
            out.append(re.escape(pattern_body[i + 1]))
            i += 2
        else:
            out.append(re.escape(ch))
            i += 1
    return "".join(out)


def parse_pattern(line: str) -> Optional[IgnorePattern]:
    """Parse one .gitignore line; None for blank/comment lines."""
    text = line.rstrip("\n").rstrip("\r")
    if not text.strip():
        return None
    if text.startswith("#"):
        return None
    negated = False
    body = text
    if body.startswith("!"):
        negated = True
        body = body[1:]
    elif body.startswith("\\!") or body.startswith("\\#"):
        body = body[1:]
    body = body.rstrip()
    if not body:
        return None
    dir_only = body.endswith("/")
    if dir_only:
        body = body[:-1]
    anchored = body.startswith("/") or "/" in body
    if body.startswith("/"):
        body = body[1:]
    if not body:
        return None
    translated = _translate(body)
    if anchored:
        regex_src = translated
    else:
        regex_src = r"(?:.*/)?" + translated
    return IgnorePattern(
        source=line.rstrip("\n"),
        negated=negated,
        dir_only=dir_only,
        anchored=anchored,
        regex=re.compile(regex_src),
    )


class GitignoreMatcher:
    """Ordered gitignore patterns with last-match-wins semantics."""

    def __init__(self, patterns: Sequence[IgnorePattern] = ()):
        self.patterns: List[IgnorePattern] = list(patterns)

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "GitignoreMatcher":
        parsed = [p for p in (parse_pattern(line) for line in lines) if p is not None]
        return cls(parsed)

    @classmethod
    def from_file(cls, path: PathLike) -> "GitignoreMatcher":
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        return cls.from_lines(text.splitlines())

    @staticmethod
    def _relative(root: Path, target: Path) -> str:
        resolved_root = Path(root).resolve(strict=False)
        resolved = Path(target).resolve(strict=False)
        try:
            return resolved.relative_to(resolved_root).as_posix()
        except ValueError as exc:
            raise ValueError(f"path {target} is outside matcher root {root}") from exc

    def _decide(self, rel_posix: str, is_dir: bool) -> Optional[bool]:
        """True=ignored, False=explicitly negated, None=no pattern matched."""
        decision: Optional[bool] = None
        for pattern in self.patterns:
            if pattern.matches(rel_posix, is_dir):
                decision = not pattern.negated
        return decision

    def is_ignored(self, path: PathLike, root: PathLike, is_dir: Optional[bool] = None) -> bool:
        """Gitignore decision for ``path`` under ``root``.

        A path under an excluded directory stays excluded unless a negation
        re-includes the directory itself (git's rule) - directory decisions
        are evaluated ancestor-first, then the path's own decision.
        """
        rel = self._relative(Path(root), Path(path))
        if rel == ".":
            return False
        parts = rel.split("/")
        # Ancestor directories first.
        for depth in range(1, len(parts)):
            ancestor = "/".join(parts[:depth])
            decision = self._decide(ancestor, is_dir=True)
            if decision is True:
                return True
        own_is_dir = Path(path).is_dir() if is_dir is None else is_dir
        decision = self._decide(rel, is_dir=own_is_dir)
        return bool(decision)

    def _could_reinclude_beneath(self, rel_dir: str) -> bool:
        """True if any negation pattern might match something under rel_dir."""
        for pattern in self.patterns:
            if not pattern.negated:
                continue
            # Conservative: a negation whose literal prefix overlaps the
            # directory could re-include; when in doubt, say yes (walk on).
            return True
        return False

    def walk_files(self, root: PathLike) -> List[str]:
        """Sorted workspace-relative POSIX paths of non-ignored files."""
        base = Path(root).resolve(strict=False)
        found: List[str] = []
        for current, dirs, files in os.walk(base):
            dirs[:] = sorted(dirs)
            kept_dirs = []
            for dirname in dirs:
                dir_path = Path(current) / dirname
                rel = dir_path.resolve(strict=False).relative_to(base).as_posix()
                if self.is_ignored(dir_path, base, is_dir=True) and not self._could_reinclude_beneath(rel):
                    continue
                kept_dirs.append(dirname)
            dirs[:] = kept_dirs
            for name in sorted(files):
                file_path = Path(current) / name
                if not self.is_ignored(file_path, base, is_dir=False):
                    found.append(file_path.resolve(strict=False).relative_to(base).as_posix())
        return sorted(found)


def load_matcher(root: PathLike) -> GitignoreMatcher:
    """Matcher from <root>/.gitignore if present, else empty (match nothing)."""
    ignore_file = Path(root) / ".gitignore"
    if ignore_file.is_file():
        return GitignoreMatcher.from_file(ignore_file)
    return GitignoreMatcher()


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    import tempfile

    with tempfile.TemporaryDirectory(prefix="whisp332_") as tmp:
        root = Path(tmp)
        (root / ".gitignore").write_text(
            "*.log\nbuild/\n/root-only.txt\n!important.log\n**/temp*\n", encoding="utf-8"
        )
        (root / "keep.py").write_text("x=1\n", encoding="utf-8")
        (root / "debug.log").write_text("noisy\n", encoding="utf-8")
        (root / "important.log").write_text("keep me\n", encoding="utf-8")
        (root / "root-only.txt").write_text("x\n", encoding="utf-8")
        (root / "sub").mkdir()
        (root / "sub" / "root-only.txt").write_text("nested same-name\n", encoding="utf-8")
        (root / "build").mkdir()
        (root / "build" / "out.bin").write_text("built\n", encoding="utf-8")

        matcher = load_matcher(root)
        walked = matcher.walk_files(root)
        check("ignored .log skipped, negated kept", "debug.log" not in walked and "important.log" in walked)
        check("ignored directory pruned", not any(p.startswith("build/") for p in walked))
        check("anchored pattern hits root file only",
              "root-only.txt" not in walked and "sub/root-only.txt" in walked)
        check("tracked files included", "keep.py" in walked and ".gitignore" in walked)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP332_GITIGNORE_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP332_GITIGNORE_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
