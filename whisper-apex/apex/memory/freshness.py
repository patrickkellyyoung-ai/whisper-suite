"""Repository knowledge freshness checker for Whisper APEX.

Detects stale, missing, and untracked repository files compared against
indexed knowledge records using SHA-256 content hashes.
"""
from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


@dataclass
class IndexedFileRecord:
    """Metadata for a file recorded in the repository knowledge index."""

    rel_path: str
    sha256: str
    mtime_ns: int = 0


@dataclass
class FreshnessReport:
    """Summary of repository knowledge freshness."""

    fresh: List[str] = field(default_factory=list)
    stale: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    untracked: List[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not (self.stale or self.missing or self.untracked)

    @property
    def stale_ratio(self) -> float:
        total = len(self.fresh) + len(self.stale) + len(self.missing)
        if total == 0:
            return 0.0
        return (len(self.stale) + len(self.missing)) / total


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class FreshnessChecker:
    """Checks indexed repository knowledge against live files on disk."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()

    def snapshot_records(
        self,
        rel_paths: Iterable[str],
    ) -> List[IndexedFileRecord]:
        records: List[IndexedFileRecord] = []
        for rel in rel_paths:
            norm = rel.replace("\\", "/")
            full = self.root_dir / norm
            if full.is_file():
                stat = full.stat()
                records.append(
                    IndexedFileRecord(
                        rel_path=norm,
                        sha256=compute_file_sha256(full),
                        mtime_ns=stat.st_mtime_ns,
                    )
                )
        return records

    def check(
        self,
        records: Sequence[IndexedFileRecord],
        scan_extensions: Optional[Sequence[str]] = None,
    ) -> FreshnessReport:
        report = FreshnessReport()
        indexed_map: Dict[str, IndexedFileRecord] = {
            r.rel_path.replace("\\", "/"): r for r in records
        }

        for rel, rec in indexed_map.items():
            full = self.root_dir / rel
            if not full.is_file():
                report.missing.append(rel)
                continue
            current_hash = compute_file_sha256(full)
            if current_hash != rec.sha256:
                report.stale.append(rel)
            else:
                report.fresh.append(rel)

        if scan_extensions is not None:
            exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in scan_extensions}
            for p in self.root_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in exts:
                    rel = p.relative_to(self.root_dir).as_posix()
                    if rel not in indexed_map:
                        report.untracked.append(rel)

        report.fresh.sort()
        report.stale.sort()
        report.missing.sort()
        report.untracked.sort()
        return report


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.py").write_text("print('a')\n", encoding="utf-8")
        (root / "b.py").write_text("print('b')\n", encoding="utf-8")

        checker = FreshnessChecker(root)
        recs = checker.snapshot_records(["a.py", "b.py"])
        r1 = checker.check(recs, scan_extensions=[".py"])
        assert r1.is_clean and r1.fresh == ["a.py", "b.py"]

        # Modify a.py, delete b.py, add c.py
        (root / "a.py").write_text("print('a2')\n", encoding="utf-8")
        (root / "b.py").unlink()
        (root / "c.py").write_text("print('c')\n", encoding="utf-8")

        r2 = checker.check(recs, scan_extensions=[".py"])
        assert r2.stale == ["a.py"]
        assert r2.missing == ["b.py"]
        assert r2.untracked == ["c.py"]
        assert not r2.is_clean

    print("APEX-109 FRESHNESS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
