"""WHISP-306: `std.archive` - zip/tar.gz create, list & ZipSlip-safe extract.

Archives are an attack surface disguised as a file format: a member named
``../../evil.py`` or an absolute path turns a routine "unzip this" into an
arbitrary write. This module's extraction is safe by construction:

  * Every member path is validated *before* anything is written. In the
    default ``reject`` mode a single traversal member aborts the whole
    extraction with :class:`ArchiveSecurityError` and nothing is extracted.
  * ``skip`` mode extracts the safe members and reports the rest.
  * Absolute paths, drive-letter paths, ``..`` escapes, and tar link
    members (symlink/hardlink) / zip unix-symlink entries are all refused.
  * Destination containment is checked on the canonicalised path, so
    ``a/../..`` tricks and separator variants (``..\\`` on Windows) cannot
    slip past a string-prefix check.

Creation is deterministic: fixed zip timestamps and tar mtimes mean the
same inputs produce byte-identical archives, which the self-check proves
by hashing two consecutive creations. Listing never extracts anything.
"""

from __future__ import annotations

import os
import sys

# Running this file directly puts whisper_lang/stdlib/ first on sys.path,
# where collections.py would shadow the stdlib collections module and break
# tarfile/zipfile imports. Drop the script directory, then add the
# workspace root for the apex/whisper_lang package imports below.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(sys.argv[0]))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _SCRIPT_DIR]
_WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _WORKSPACE not in sys.path:
    sys.path.insert(0, _WORKSPACE)

import gzip
import hashlib
import io
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FIXED_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


class ArchiveError(ValueError):
    """Malformed archive or invalid create/extract input."""


class ArchiveSecurityError(ArchiveError):
    """An archive member would escape the destination directory."""


@dataclass(frozen=True)
class ArchiveEntry:
    name: str
    size: int
    is_dir: bool

    def to_dict(self) -> Dict:
        return {"name": self.name, "size": self.size, "is_dir": self.is_dir}


@dataclass
class ExtractReport:
    extracted: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"extracted": list(self.extracted), "skipped": list(self.skipped)}


def _validate_member_name(name: str) -> None:
    """Reject one member name that could escape its destination."""
    if not name or name.strip() == "":
        raise ArchiveSecurityError("empty archive member name")
    # Windows separators and drive letters count as traversal too.
    unified = name.replace("\\", "/")
    if unified.startswith("/") or (len(unified) > 1 and unified[1] == ":"):
        raise ArchiveSecurityError(f"absolute archive member path rejected: {name!r}")
    parts = [p for p in unified.split("/") if p not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ArchiveSecurityError(f"path traversal in archive member rejected: {name!r}")


def safe_member_path(dest: Union[str, Path], member_name: str) -> Path:
    """Canonical destination path for a member, proven inside ``dest``."""
    _validate_member_name(member_name)
    root = Path(dest).resolve(strict=False)
    unified = member_name.replace("\\", "/")
    parts = [p for p in unified.split("/") if p not in ("", ".")]
    target = root.joinpath(*parts).resolve(strict=False) if parts else root
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ArchiveSecurityError(f"archive member escapes destination: {member_name!r}") from exc
    return target


def _detect_kind(path: Path) -> str:
    if zipfile.is_zipfile(path):
        return "zip"
    if tarfile.is_tarfile(path):
        return "tar"
    raise ArchiveError(f"not a zip or tar archive: {path}")


def _read_sources(files: Dict[str, Union[bytes, Path]]) -> List[Tuple[str, bytes]]:
    items = []
    for arcname, source in files.items():
        _validate_member_name(arcname)
        if arcname.endswith("/"):
            arcname = arcname.rstrip("/")
        data = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
        items.append((arcname, data))
    return items


def create_zip(archive_path: Union[str, Path], files: Dict[str, Union[bytes, Path]]) -> Path:
    """Create a deterministic zip (fixed timestamps) from name -> bytes/path."""
    target = Path(archive_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in sorted(_read_sources(files)):
            info = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return target


def create_targz(archive_path: Union[str, Path], files: Dict[str, Union[bytes, Path]]) -> Path:
    """Create a deterministic .tar.gz (zeroed mtimes) from name -> bytes/path."""
    target = Path(archive_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # gzip header carries mtime by default; pin it to 0 for byte determinism.
    with open(target, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, mtime=0, fileobj=raw) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                for arcname, data in sorted(_read_sources(files)):
                    info = tarfile.TarInfo(arcname)
                    info.size = len(data)
                    info.mtime = 0
                    info.mode = 0o644
                    tf.addfile(info, io.BytesIO(data))
    return target


def list_archive(path: Union[str, Path]) -> List[ArchiveEntry]:
    """List members without extracting anything."""
    target = Path(path)
    kind = _detect_kind(target)
    entries = []
    if kind == "zip":
        with zipfile.ZipFile(target) as zf:
            for info in zf.infolist():
                entries.append(ArchiveEntry(info.filename, info.file_size, info.is_dir()))
    else:
        with tarfile.open(target, "r:*") as tf:
            for member in tf.getmembers():
                entries.append(ArchiveEntry(member.name, member.size, member.isdir()))
    return entries


def _zip_is_symlink(info: zipfile.ZipInfo) -> bool:
    return bool(info.external_attr >> 16) and (info.external_attr >> 28) == 0o12


def extract_archive(
    archive_path: Union[str, Path],
    dest: Union[str, Path],
    *,
    on_traversal: str = "reject",
) -> ExtractReport:
    """Extract a zip/tar archive into ``dest`` with ZipSlip protection.

    ``on_traversal="reject"`` (default): any unsafe member aborts the whole
    extraction before a single byte is written. ``"skip"``: unsafe members
    are reported in ``skipped`` and the safe ones are extracted.
    """
    if on_traversal not in ("reject", "skip"):
        raise ValueError(f"on_traversal must be 'reject' or 'skip', got {on_traversal!r}")
    source = Path(archive_path)
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    kind = _detect_kind(source)
    report = ExtractReport()

    def classify(name: str) -> Optional[Path]:
        try:
            return safe_member_path(root, name)
        except ArchiveSecurityError:
            if on_traversal == "reject":
                raise
            report.skipped.append(name)
            return None

    if kind == "zip":
        with zipfile.ZipFile(source) as zf:
            plan = []
            for info in zf.infolist():
                if _zip_is_symlink(info):
                    if on_traversal == "reject":
                        raise ArchiveSecurityError(f"symlink archive member rejected: {info.filename!r}")
                    report.skipped.append(info.filename)
                    continue
                target = classify(info.filename)
                if target is not None:
                    plan.append((info, target))
            for info, target in plan:
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info.filename))
                report.extracted.append(info.filename)
    else:
        with tarfile.open(source, "r:*") as tf:
            plan = []
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    if on_traversal == "reject":
                        raise ArchiveSecurityError(f"link archive member rejected: {member.name!r}")
                    report.skipped.append(member.name)
                    continue
                target = classify(member.name)
                if target is not None:
                    plan.append((member, target))
            for member, target in plan:
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    if on_traversal == "reject":
                        raise ArchiveSecurityError(f"special archive member rejected: {member.name!r}")
                    report.skipped.append(member.name)
                    continue
                handle = tf.extractfile(member)
                data = handle.read() if handle is not None else b""
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                report.extracted.append(member.name)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    import tempfile

    with tempfile.TemporaryDirectory(prefix="whisp306_") as tmp:
        root = Path(tmp)
        files = {"pkg/a.txt": b"alpha", "pkg/sub/b.txt": b"beta" * 100}

        zip_path = create_zip(root / "a.zip", files)
        again = create_zip(root / "a2.zip", files)
        check("zip creation is deterministic",
              hashlib.sha256(zip_path.read_bytes()).hexdigest()
              == hashlib.sha256(again.read_bytes()).hexdigest())
        check("zip listing matches inputs",
              [e.name for e in list_archive(zip_path)] == ["pkg/a.txt", "pkg/sub/b.txt"])

        out = root / "out-zip"
        report = extract_archive(zip_path, out)
        check("zip round-trip restores bytes",
              (out / "pkg/a.txt").read_bytes() == b"alpha" and len(report.extracted) == 2)

        tar_path = create_targz(root / "a.tar.gz", files)
        out_tar = root / "out-tar"
        extract_archive(tar_path, out_tar)
        check("tar.gz round-trip restores bytes", (out_tar / "pkg/sub/b.txt").read_bytes() == b"beta" * 100)

        # ZipSlip payload: one good member, one traversal member.
        evil = root / "evil.zip"
        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("good.txt", "ok")
            zf.writestr("../escape.txt", "pwned")
        dest = root / "dest"
        rejected = False
        try:
            extract_archive(evil, dest)
        except ArchiveSecurityError:
            rejected = True
        check("traversal payload rejected wholesale", rejected)
        check("nothing extracted on reject", not (dest / "good.txt").exists())
        check("nothing escaped the destination", not (root / "escape.txt").exists())

        skipped = extract_archive(evil, root / "dest2", on_traversal="skip")
        check("skip mode extracts safe members only",
              skipped.extracted == ["good.txt"] and skipped.skipped == ["../escape.txt"])

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP306_ARCHIVE_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP306_ARCHIVE_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
