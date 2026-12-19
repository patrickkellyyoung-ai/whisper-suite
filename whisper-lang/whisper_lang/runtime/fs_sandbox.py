"""WHISP-667: path-scoped filesystem sandbox (``--allow-fs=./data``).

Programs get no filesystem authority beyond the directories they were
explicitly granted. The sandbox is configured from CLI-style flags:

===========================  ============================================
``--allow-fs=./data,./tmp``  read *and* write below the given roots
``--allow-read=./data``      read-only roots
``--allow-write=./out``      write-only roots
``--deny-fs=./data/secrets`` deny below the given roots (deny wins)
``--allow-fs``               (no ``=``) everything is allowed
===========================  ============================================

Every path is canonicalised with :func:`os.path.realpath` before the
containment check, so ``./data/../../etc/passwd``, symlinks that point
outside an allowed root, and directory symlink swaps all fail closed.
Permissions are semantic: a read grant does not permit writes, a write
grant does not permit reads, and a rename needs write access to *both*
ends. Each decision is recorded for auditing.

>>> fs = SandboxFS.from_flags(["--allow-fs=./data"], base=".")
... fs.write_text("data/notes.txt", "hi")      # allowed
... fs.read_text("data/notes.txt")             # allowed
... fs.read_text("../../etc/passwd")           # FsAccessDenied
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence, Union

__all__ = [
    "FsSandboxError",
    "FsAccessDenied",
    "PermissionDenied",
    "FsDecision",
    "FsRule",
    "SandboxFS",
    "parse_fs_flags",
]

PathLike = Union[str, "os.PathLike[str]"]

_ALLOW_FLAGS = {"--allow-fs": ("read", "write"), "--allow-read": ("read",),
                "--allow-write": ("write",)}
_DENY_FLAGS = {"--deny-fs": ("read", "write"), "--deny-read": ("read",),
               "--deny-write": ("write",)}


class FsSandboxError(ValueError):
    """Raised for invalid sandbox configuration or invalid paths."""


class FsAccessDenied(PermissionError):
    """A filesystem operation was not granted by the sandbox."""

    def __init__(self, operation: str, path: str, reason: str):
        super().__init__(f"{operation} denied for {path!r}: {reason}")
        self.operation = operation
        self.path = path
        self.reason = reason


#: Same shape as ``runtime.capability_sandbox.PermissionDenied`` so callers
#: that already catch that name keep working.
PermissionDenied = FsAccessDenied


@dataclass(frozen=True)
class FsDecision:
    operation: str
    path: str
    allowed: bool
    reason: str


@dataclass(frozen=True)
class FsRule:
    root: Path        # canonical absolute root
    modes: frozenset  # subset of {"read", "write"}
    deny: bool = False

    def covers(self, target: str, mode: str) -> bool:
        return mode in self.modes and _is_inside(target, str(self.root))


def _canonical(path: PathLike) -> str:
    text = os.fspath(path)
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    if "\x00" in text:
        raise FsSandboxError(f"path contains a NUL byte: {text!r}")
    if not text:
        raise FsSandboxError("empty path")
    return os.path.realpath(os.path.abspath(text))


def _is_inside(target: str, root: str) -> bool:
    target = os.path.normcase(target)
    root = os.path.normcase(root)
    if target == root:
        return True
    return target.startswith(root + os.sep)


def parse_fs_flags(flags: Sequence[str], base: PathLike = ".") -> tuple[list[FsRule], bool]:
    """Turn filesystem flags into rules; returns ``(rules, allow_everything)``."""
    base_path = Path(base)
    rules: list[FsRule] = []
    allow_everything = False
    for raw in flags:
        flag, _, value = raw.partition("=")
        flag = flag.strip()
        if flag not in _ALLOW_FLAGS and flag not in _DENY_FLAGS:
            continue
        deny = flag in _DENY_FLAGS
        modes = frozenset(_ALLOW_FLAGS.get(flag) or _DENY_FLAGS[flag])
        if not value:
            if deny:
                # A bare deny list would forbid everything; that is what
                # no flags already mean, so treat it as a no-op.
                continue
            allow_everything = True
            continue
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            candidate = Path(item).expanduser()
            if not candidate.is_absolute():
                candidate = base_path / candidate
            rules.append(FsRule(Path(_canonical(candidate)), modes, deny))
    return rules, allow_everything


class SandboxFS:
    """A filesystem façade that only touches granted paths."""

    def __init__(self, rules: Iterable[FsRule] = (), *, base: PathLike = ".",
                 allow_everything: bool = False, audit: bool = True) -> None:
        self.base = Path(base).expanduser().resolve()
        self.rules = tuple(rules)
        self.allow_everything = bool(allow_everything)
        self.audit_enabled = audit
        self.decisions: list[FsDecision] = []

    # -- construction -------------------------------------------------
    @classmethod
    def from_flags(cls, flags: Sequence[str], base: PathLike = ".",
                   audit: bool = True) -> "SandboxFS":
        rules, allow_everything = parse_fs_flags(flags, base)
        return cls(rules, base=base, allow_everything=allow_everything, audit=audit)

    @classmethod
    def read_only(cls, roots: Sequence[PathLike], base: PathLike = ".") -> "SandboxFS":
        return cls([FsRule(Path(_canonical(Path(base) / r if not Path(r).is_absolute() else r)),
                           frozenset({"read"})) for r in roots], base=base)

    def allow(self, root: PathLike, modes: Iterable[str] = ("read", "write")) -> "SandboxFS":
        target = Path(root).expanduser()
        if not target.is_absolute():
            target = self.base / target
        self.rules = self.rules + (FsRule(Path(_canonical(target)), frozenset(modes)),)
        return self

    def deny(self, root: PathLike, modes: Iterable[str] = ("read", "write")) -> "SandboxFS":
        target = Path(root).expanduser()
        if not target.is_absolute():
            target = self.base / target
        self.rules = self.rules + (FsRule(Path(_canonical(target)), frozenset(modes),
                                          True),)
        return self

    # -- checks -------------------------------------------------------
    def allowed(self, path: PathLike, mode: str = "read") -> bool:
        try:
            self.check(path, mode)
        except FsAccessDenied:
            return False
        return True

    def check(self, path: PathLike, mode: str = "read") -> Path:
        """Validate one path for ``read``/``write`` and return it as a Path."""
        if mode not in ("read", "write"):
            raise FsSandboxError(f"unknown access mode {mode!r}")
        raw_text = os.fspath(path) if isinstance(path, (str, os.PathLike)) else None
        if raw_text is None or not str(raw_text).strip():
            self._record(mode, "<empty>", False, "empty path")
            raise FsSandboxError("empty path")
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.base / candidate
        try:
            target = _canonical(candidate)
        except FsSandboxError as exc:
            self._record(mode, str(candidate), False, str(exc))
            raise
        if self.allow_everything:
            self._record(mode, target, True, "sandbox grants everything")
            return Path(target)
        for rule in self.rules:
            if rule.deny and rule.covers(target, mode):
                reason = f"denied by rule {rule.root} ({'/'.join(sorted(rule.modes))})"
                self._record(mode, target, False, reason)
                raise FsAccessDenied(mode, target, reason)
        reasons = []
        for rule in self.rules:
            if rule.deny or mode not in rule.modes:
                continue
            if rule.covers(target, mode):
                self._record(mode, target, True, f"granted by {rule.root}")
                return Path(target)
            reasons.append(str(rule.root))
        granted = [str(r.root) for r in self.rules if not r.deny and mode in r.modes]
        reason = (f"no {mode} grant covers it (granted roots: {granted or 'none'})")
        self._record(mode, target, False, reason)
        raise FsAccessDenied(mode, target, reason)

    def _record(self, operation: str, path: str, allowed: bool, reason: str) -> None:
        if self.audit_enabled:
            self.decisions.append(FsDecision(operation, path, allowed, reason))

    @property
    def denied_count(self) -> int:
        return sum(1 for d in self.decisions if not d.allowed)

    @property
    def allowed_count(self) -> int:
        return sum(1 for d in self.decisions if d.allowed)

    def reset_audit(self) -> None:
        self.decisions.clear()

    # -- file operations ---------------------------------------------
    def read_text(self, path: PathLike, encoding: str = "utf-8") -> str:
        return self.check(path, "read").read_text(encoding=encoding)

    def read_bytes(self, path: PathLike) -> bytes:
        return self.check(path, "read").read_bytes()

    def write_text(self, path: PathLike, data: str, encoding: str = "utf-8") -> int:
        target = self.check(path, "write")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target.write_text(data, encoding=encoding)

    def write_bytes(self, path: PathLike, data: bytes) -> int:
        target = self.check(path, "write")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target.write_bytes(data)

    def append_text(self, path: PathLike, data: str, encoding: str = "utf-8") -> int:
        target = self.check(path, "write")
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding=encoding, newline="") as handle:
            return handle.write(data)

    def open(self, path: PathLike, mode: str = "r", **kwargs):
        """Open with the mode's implied permission (``r`` read, ``w/a/x`` write)."""
        if not mode or mode[0] not in "rwax":
            raise FsSandboxError(f"unsupported mode {mode!r}")
        target = self.check(path, "read" if mode[0] == "r" else "write")
        return open(target, mode, **kwargs)

    def exists(self, path: PathLike) -> bool:
        return self.check(path, "read").exists()

    def is_file(self, path: PathLike) -> bool:
        return self.check(path, "read").is_file()

    def is_dir(self, path: PathLike) -> bool:
        return self.check(path, "read").is_dir()

    def listdir(self, path: PathLike = ".") -> list[str]:
        return sorted(os.listdir(self.check(path, "read")))

    def walk(self, path: PathLike = ".") -> Iterator[tuple[Path, list[str], list[str]]]:
        return os.walk(self.check(path, "read"))

    def glob(self, pattern: str, path: PathLike = ".") -> list[Path]:
        root = self.check(path, "read")
        results = []
        for match in sorted(root.glob(pattern)):
            try:
                results.append(self.check(match, "read"))
            except FsAccessDenied:
                continue
        return results

    def mkdir(self, path: PathLike, parents: bool = True, exist_ok: bool = True) -> Path:
        target = self.check(path, "write")
        target.mkdir(parents=parents, exist_ok=exist_ok)
        return target

    def remove(self, path: PathLike, missing_ok: bool = False) -> None:
        target = self.check(path, "write")
        try:
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        except FileNotFoundError:
            if not missing_ok:
                raise

    def rename(self, source: PathLike, destination: PathLike) -> Path:
        src = self.check(source, "write")
        dst = self.check(destination, "write")
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(src, dst)
        return dst

    def copy(self, source: PathLike, destination: PathLike) -> Path:
        src = self.check(source, "read")
        dst = self.check(destination, "write")
        dst.parent.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copyfile(src, dst))

    def describe(self) -> str:
        if self.allow_everything:
            return "fs sandbox: ALLOW ALL"
        lines = [f"fs sandbox: base={self.base}"]
        for rule in self.rules:
            kind = "deny" if rule.deny else "allow"
            lines.append(f"  {kind} {rule.root} [{','.join(sorted(rule.modes))}]")
        if not self.rules:
            lines.append("  (no grants - all filesystem access denied)")
        return "\n".join(lines)
