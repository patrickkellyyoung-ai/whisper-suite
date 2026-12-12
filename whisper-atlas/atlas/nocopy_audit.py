"""No-copy filesystem snapshot auditor (ATLAS-015).

Captures a recursive listing of files (relative path, size, mtime_ns) before and
after an operation and flags unauthorized *weight file* writes: any weight file
that was added, modified, resized, or otherwise changed, plus any file of
unknown type whose content-size matches a pre-existing weight (a likely copy).

Pure stdlib. Weight files are recognised by extension (.gguf, .safetensors,
.bin, .pt, .pth, .ckpt, .onnx, .npy, .npz) unless the caller overrides it.

Usage:
    snap_before = snapshot(root)
    ... operation ...
    report = audit(snap_before, snapshot(root))
    report.ok  # True when no unauthorized weight writes

    with NoCopyAudit(root) as a:
        ...
    a.report.ok

Pass token on self-test: ATLAS-015 PASS
"""
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

WEIGHT_EXTENSIONS = frozenset(
    {".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".npy", ".npz"}
)

# path (posix-style, relative to root) -> (size, mtime_ns)
Snapshot = Dict[str, Tuple[int, int]]


def is_weight_file(rel_path: str, extensions: Iterable[str] = WEIGHT_EXTENSIONS) -> bool:
    return Path(rel_path).suffix.lower() in set(extensions)


def snapshot(root, follow_symlinks: bool = False) -> Snapshot:
    """Recursively record (size, mtime_ns) for every regular file under root.

    Raises FileNotFoundError if root does not exist. Files that vanish mid-walk
    are skipped rather than aborting the capture.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"audit root is not a directory: {root_path}")
    snap: Snapshot = {}
    for dirpath, _dirs, files in os.walk(root_path, followlinks=follow_symlinks):
        for name in files:
            full = os.path.join(dirpath, name)
            try:
                st = os.stat(full) if follow_symlinks else os.lstat(full)
            except OSError:
                continue
            import stat as _stat

            if not _stat.S_ISREG(st.st_mode):
                continue
            rel = Path(full).relative_to(root_path).as_posix()
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


@dataclass
class AuditReport:
    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    modified: List[str] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    suspected_copies: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def summary(self) -> str:
        if self.ok:
            return (
                f"OK: no unauthorized weight writes "
                f"(added={len(self.added)} removed={len(self.removed)} modified={len(self.modified)})"
            )
        return "VIOLATION: " + "; ".join(self.violations)


def audit(
    before: Snapshot,
    after: Snapshot,
    allowed: Optional[Iterable[str]] = None,
    extensions: Iterable[str] = WEIGHT_EXTENSIONS,
) -> AuditReport:
    """Diff two snapshots. `allowed` is a set of relative paths that may change."""
    allow = {Path(p).as_posix() for p in (allowed or ())}
    exts = set(extensions)
    rep = AuditReport()
    rep.added = sorted(set(after) - set(before))
    rep.removed = sorted(set(before) - set(after))
    rep.modified = sorted(p for p in set(before) & set(after) if before[p] != after[p])

    for p in rep.added:
        if is_weight_file(p, exts) and p not in allow:
            rep.violations.append(f"weight file added: {p} ({after[p][0]} bytes)")
    for p in rep.modified:
        if is_weight_file(p, exts) and p not in allow:
            rep.violations.append(f"weight file modified: {p}")
    for p in rep.removed:
        if is_weight_file(p, exts) and p not in allow:
            rep.violations.append(f"weight file removed: {p}")

    # Likely copies: a new file (any extension) whose size equals an existing
    # weight file's size and is non-trivial (>= 64 KiB), e.g. a renamed duplicate.
    weight_sizes: Dict[int, str] = {
        sz: p for p, (sz, _m) in before.items() if is_weight_file(p, exts) and sz >= 65536
    }
    for p in rep.added:
        if p in allow or is_weight_file(p, exts):
            continue
        sz = after[p][0]
        if sz in weight_sizes:
            rep.suspected_copies.append((p, weight_sizes[sz]))
            rep.violations.append(
                f"suspected renamed weight copy: {p} matches size of {weight_sizes[sz]}"
            )
    return rep


class NoCopyAudit:
    """Context manager: snapshot on enter, audit on exit."""

    def __init__(self, root, allowed=None, extensions: Iterable[str] = WEIGHT_EXTENSIONS):
        self.root = Path(root)
        self.allowed = list(allowed or [])
        self.extensions = tuple(extensions)
        self.before: Snapshot = {}
        self.report: Optional[AuditReport] = None

    def __enter__(self) -> "NoCopyAudit":
        self.before = snapshot(self.root)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.report = audit(self.before, snapshot(self.root), self.allowed, self.extensions)
        return False

    def assert_clean(self) -> None:
        if self.report is None:
            raise RuntimeError("audit has not completed")
        if not self.report.ok:
            raise AssertionError(self.report.summary())


def _selftest() -> int:
    failures: List[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "models").mkdir()
        weight = root / "models" / "tiny.gguf"
        weight.write_bytes(os.urandom(256 * 1024))
        (root / "notes.txt").write_text("hello")

        # 1. Zero weight files added -> passes (non-weight write is fine).
        with NoCopyAudit(root) as a:
            (root / "log.txt").write_text("operation log")
        check("passes when zero weight files added", a.report.ok and "log.txt" in a.report.added)

        # 2. Synthetic 1MB duplicate weight write -> detected.
        with NoCopyAudit(root) as a:
            (root / "models" / "dup.safetensors").write_bytes(os.urandom(1024 * 1024))
        check(
            "detects synthetic 1MB duplicate weight write",
            (not a.report.ok) and any("dup.safetensors" in v for v in a.report.violations),
        )

        # 3. Renamed copy (non-weight extension, same size) -> detected.
        with NoCopyAudit(root) as a:
            (root / "models" / "sneaky.dat").write_bytes(weight.read_bytes())
        check("detects renamed duplicate by size", bool(a.report.suspected_copies) and not a.report.ok)

        # 4. Modification of existing weight -> detected.
        with NoCopyAudit(root) as a:
            with open(weight, "ab") as fh:
                fh.write(b"x")
        check("detects in-place weight modification", any("modified" in v for v in a.report.violations))

        # 5. Allowed path is exempt.
        with NoCopyAudit(root, allowed=["models/ok.gguf"]) as a:
            (root / "models" / "ok.gguf").write_bytes(b"abc")
        check("allow-list exempts authorized write", a.report.ok)

        # 6. Weight removal detected.
        with NoCopyAudit(root) as a:
            weight.unlink()
        check("detects weight removal", any("removed" in v for v in a.report.violations))

        # 7. Missing root raises.
        try:
            snapshot(root / "nope")
            check("missing root raises FileNotFoundError", False)
        except FileNotFoundError:
            check("missing root raises FileNotFoundError", True)

        # 8. assert_clean raises on violation.
        try:
            with NoCopyAudit(root) as a:
                (root / "z.pt").write_bytes(b"1")
            a.assert_clean()
            check("assert_clean raises on violation", False)
        except AssertionError:
            check("assert_clean raises on violation", True)

    if failures:
        print(f"ATLAS-015 FAIL: {failures}")
        return 1
    print("ATLAS-015 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
