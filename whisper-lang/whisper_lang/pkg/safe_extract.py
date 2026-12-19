"""WHISP-673: zero-trust package extraction.

Installing a package means unpacking attacker-controlled bytes into a
directory the user trusts. Every layer below is hostile: entry names, entry
types, declared sizes, and the archive's own CRC. This module never trusts
any of them.

Guards, in the order they run:

1. **Archive checksum** — optional ``expected_sha256`` compared before a
   single byte is unpacked.
2. **Entry-name normalisation** — rejects absolute paths (``/etc/passwd``),
   Windows drive and UNC forms (``C:\\evil``, ``\\\\host\\share``), backslash
   smuggling, ``..`` traversal (ZipSlip), embedded NULs, NTFS alternate data
   streams (``file:w``), Windows reserved device names (``CON``, ``NUL``,
   ``COM1``…), and trailing dots/spaces that Windows silently strips.
3. **Symlink refusal** — zip entries flagged as symlinks are rejected unless
   the policy opts in, and even then the link target must stay inside the
   extraction root. Nothing is created before the target is proven contained.
4. **Duplicate / case-collision refusal** — two entries that normalise to the
   same path (``a/./b`` vs ``a/b``, or ``README`` vs ``readme`` on a
   case-insensitive filesystem) are ambiguous, so the archive is rejected.
5. **Size-bomb caps** — per-file bytes, total bytes, file count, and
   compression ratio are enforced from the central directory *and again*
   while reading, because declared sizes can lie.
6. **CRC validation** — ``testzip()`` before writing.

Extraction is transactional: files land in a sibling staging directory and
only ``os.replace`` publishes them, so a rejected archive never leaves a
partial install behind.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

PASS_TOKEN = "WHISP-673 PASS"

__all__ = [
    "PASS_TOKEN", "DEFAULT_POLICY", "ExtractionError", "ExtractionPolicy",
    "ExtractionReport", "ExtractedFile", "normalize_entry", "preflight",
    "extract_zip", "extract_dir", "verify_tree",
]

_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_RESERVED = {"CON", "PRN", "AUX", "NUL",
             *(f"COM{i}" for i in range(1, 10)),
             *(f"LPT{i}" for i in range(1, 10))}
_CHUNK = 64 * 1024


class ExtractionError(ValueError):
    """Raised when an archive or directory fails a zero-trust check."""

    def __init__(self, problems: Iterable[str] | str):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("unsafe extraction: " + "; ".join(self.problems))


@dataclass(frozen=True)
class ExtractionPolicy:
    """Hard limits applied to every archive."""

    max_files: int = 2_000
    max_file_bytes: int = 8 * 1024 * 1024
    max_total_bytes: int = 64 * 1024 * 1024
    max_ratio: float = 250.0
    allow_symlinks: bool = False
    strip_common_root: bool = False

    def __post_init__(self) -> None:
        for name in ("max_files", "max_file_bytes", "max_total_bytes"):
            if getattr(self, name) <= 0:
                raise ValueError(f"policy {name} must be positive")
        if self.max_ratio <= 0:
            raise ValueError("policy max_ratio must be positive")


DEFAULT_POLICY = ExtractionPolicy()


@dataclass
class ExtractedFile:
    name: str
    size: int
    sha256: str

    def to_dict(self) -> dict:
        return {"name": self.name, "size": self.size, "sha256": self.sha256}


@dataclass
class ExtractionReport:
    dest: Path
    files: list[ExtractedFile] = field(default_factory=list)
    total_bytes: int = 0
    tree_sha256: str = ""

    def names(self) -> list[str]:
        return [f.name for f in self.files]

    def to_dict(self) -> dict:
        return {"dest": str(self.dest), "total_bytes": self.total_bytes,
                "tree_sha256": self.tree_sha256,
                "files": [f.to_dict() for f in self.files]}


# --- entry-name normalisation -------------------------------------------------

def normalize_entry(name: str) -> str:
    """Return a safe POSIX relative entry name or raise :class:`ExtractionError`."""
    raw = str(name)
    if not raw:
        raise ExtractionError("empty zip entry name")
    if "\x00" in raw:
        raise ExtractionError(f"zip entry contains NUL byte: {raw!r}")
    norm = raw.replace("\\", "/")
    if norm.startswith("//"):
        raise ExtractionError(f"UNC path entry is not allowed: {raw!r}")
    if norm.startswith("/"):
        raise ExtractionError(f"absolute zip entry is not allowed: {raw!r}")
    if _DRIVE_RE.match(norm):
        raise ExtractionError(f"drive-letter zip entry is not allowed: {raw!r}")

    parts: list[str] = []
    for part in norm.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ExtractionError(f"ZipSlip entry escapes the install dir: {raw!r}")
        upper = part.upper()
        stem = upper.split(".")[0]
        if upper in _RESERVED or stem in _RESERVED:
            raise ExtractionError(f"Windows reserved device name in entry: {raw!r}")
        if part.endswith(" ") or part.endswith("."):
            raise ExtractionError(f"entry has a trailing dot/space (Windows strips it): {raw!r}")
        if ":" in part:
            raise ExtractionError(f"alternate data stream syntax in entry: {raw!r}")
        parts.append(part)
    if not parts:
        raise ExtractionError(f"entry normalises to nothing: {raw!r}")
    return "/".join(parts)


def _is_symlink_member(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(mode)


def _resolve_contained(root: Path, rel: str) -> Path:
    target = (root / PurePosixPath(rel)).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ExtractionError(f"entry {rel!r} escapes the extraction root")
    return target


def _strip_root(names: list[str]) -> list[str]:
    """Drop a single shared top-level directory (``pkg-1.0/setup.wh`` -> ``setup.wh``)."""
    if len(names) < 2:
        return names
    firsts = {n.split("/", 1)[0] for n in names}
    if len(firsts) != 1 or any("/" not in n for n in names):
        return names
    return [n.split("/", 1)[1] for n in names]


# --- planning -----------------------------------------------------------------

@dataclass
class _Plan:
    names: list[str]
    infos: list[zipfile.ZipInfo]
    total_bytes: int


def _plan(infos: list[zipfile.ZipInfo], policy: ExtractionPolicy) -> _Plan:
    problems: list[str] = []
    if len(infos) > policy.max_files:
        raise ExtractionError(
            f"archive has {len(infos)} files, policy allows {policy.max_files}")

    normalized: list[str] = []
    kept: list[zipfile.ZipInfo] = []
    for info in infos:
        if _is_symlink_member(info) and not policy.allow_symlinks:
            raise ExtractionError(f"symlink entry is not allowed: {info.filename!r}")
        normalized.append(normalize_entry(info.filename))
        kept.append(info)

    if policy.strip_common_root:
        deduped = _strip_root(normalized)
        if len(deduped) == len(normalized):
            deduped = normalized
        normalized = deduped

    seen: dict[str, str] = {}
    total = 0
    for rel, info in zip(normalized, kept):
        key = rel.casefold()
        if key in seen:
            problems.append(f"duplicate/case-colliding entries {seen[key]!r} and {rel!r}")
        seen[key] = rel
        size = int(info.file_size)
        if size > policy.max_file_bytes:
            problems.append(f"entry {rel!r} is {size} bytes, per-file limit is "
                            f"{policy.max_file_bytes}")
        comp = int(info.compress_size)
        if size > 0 and comp == 0:
            problems.append(f"entry {rel!r} declares {size} bytes with no compressed data")
        elif comp > 0 and size / comp > policy.max_ratio:
            problems.append(f"entry {rel!r} has compression ratio {size / comp:.0f}x "
                            f"(limit {policy.max_ratio:.0f}x) — size bomb")
        total += size
    if total > policy.max_total_bytes:
        problems.append(f"archive expands to {total} bytes, limit is {policy.max_total_bytes}")
    if problems:
        raise ExtractionError(problems)
    return _Plan(normalized, kept, total)


def preflight(archive: str | os.PathLike[str],
              policy: ExtractionPolicy = DEFAULT_POLICY) -> list[str]:
    """Dry-run the guards: return problems without writing anything."""
    path = Path(archive)
    try:
        with zipfile.ZipFile(path) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            _plan(infos, policy)
    except ExtractionError as exc:
        return exc.problems
    except (zipfile.BadZipFile, OSError) as exc:
        return [f"cannot read archive {path.name}: {exc}"]
    return []


# --- extraction ---------------------------------------------------------------

def _read_limited(zf: zipfile.ZipFile, info: zipfile.ZipInfo, rel: str,
                  policy: ExtractionPolicy, budget: int) -> bytes:
    """Read one entry, re-checking the caps against real bytes."""
    limit = min(policy.max_file_bytes, budget)
    chunks: list[bytes] = []
    got = 0
    digest = hashlib.sha256()
    with zf.open(info) as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            got += len(chunk)
            if got > policy.max_file_bytes:
                raise ExtractionError(f"entry {rel!r} exceeded per-file limit while reading")
            if got > limit:
                raise ExtractionError(f"entry {rel!r} exceeded the remaining total budget")
            digest.update(chunk)
            chunks.append(chunk)
    return b"".join(chunks)


def _make_link(root: Path, rel: str, payload: bytes) -> None:
    target_text = payload.decode("utf-8", "surrogateescape").strip()
    if not target_text or os.path.isabs(target_text) or _DRIVE_RE.match(target_text):
        raise ExtractionError(f"symlink {rel!r} points at an absolute target")
    link_path = _resolve_contained(root, rel)
    link_path.parent.mkdir(parents=True, exist_ok=True)
    _resolve_contained(link_path.parent, target_text)
    try:
        os.symlink(target_text, link_path)
    except OSError as exc:  # pragma: no cover - platform privilege dependent
        raise ExtractionError(f"cannot create symlink {rel!r}: {exc}") from exc


def extract_zip(archive: str | os.PathLike[str], dest_dir: str | os.PathLike[str],
                policy: ExtractionPolicy = DEFAULT_POLICY, *,
                expected_sha256: str | None = None) -> ExtractionReport:
    """Safely extract ``archive`` into a fresh ``dest_dir`` (transactional)."""
    path = Path(archive)
    if not path.is_file():
        raise ExtractionError(f"archive not found: {path}")

    if expected_sha256:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        actual = h.hexdigest()
        if actual.lower() != expected_sha256.lower().removeprefix("sha256:"):
            raise ExtractionError(f"archive checksum mismatch: expected {expected_sha256}, "
                                  f"got {actual}")

    dest = Path(dest_dir)
    parent = dest.parent
    parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ExtractionError(f"corrupt zip entry (CRC): {bad!r}")
        infos = [i for i in zf.infolist() if not i.is_dir()]
        plan = _plan(infos, policy)

        staging = Path(tempfile.mkdtemp(prefix=".whisper-extract-", dir=str(parent)))
        report = ExtractionReport(dest=dest)
        try:
            budget = policy.max_total_bytes
            for rel, info in zip(plan.names, plan.infos):
                target = _resolve_contained(staging, rel)
                if _is_symlink_member(info):
                    payload = zf.read(info)
                    budget -= len(payload)
                    if budget < 0:
                        raise ExtractionError("archive exceeded the total size budget")
                    _make_link(staging, rel, payload)
                    continue
                data = _read_limited(zf, info, rel, policy, budget)
                budget -= len(data)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                report.files.append(ExtractedFile(
                    name=rel, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
                report.total_bytes += len(data)

            from whisper_lang.pkg.lockfile_v2 import hash_tree
            report.tree_sha256 = hash_tree(staging)

            if dest.exists():
                shutil.rmtree(dest)
            os.replace(staging, dest)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return report


def extract_dir(src: str | os.PathLike[str], dest_dir: str | os.PathLike[str],
                policy: ExtractionPolicy = DEFAULT_POLICY) -> ExtractionReport:
    """Copy a local package tree with the same guards (symlinks never followed)."""
    root = Path(src)
    if not root.is_dir():
        raise ExtractionError(f"source directory not found: {root}")
    dest = Path(dest_dir)
    report = ExtractionReport(dest=dest)
    files: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git"))
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if full.is_symlink():
                raise ExtractionError(f"symlink in package tree is not allowed: {full}")
            rel = normalize_entry(full.relative_to(root).as_posix())
            files.append((rel, full))

    if len(files) > policy.max_files:
        raise ExtractionError(f"directory has {len(files)} files, policy allows "
                              f"{policy.max_files}")
    total = sum(f.stat().st_size for _, f in files)
    if total > policy.max_total_bytes:
        raise ExtractionError(f"directory is {total} bytes, limit is {policy.max_total_bytes}")
    for rel, full in files:
        size = full.stat().st_size
        if size > policy.max_file_bytes:
            raise ExtractionError(f"{rel!r} is {size} bytes, per-file limit is "
                                  f"{policy.max_file_bytes}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".whisper-copy-", dir=str(dest.parent)))
    try:
        for rel, full in files:
            data = full.read_bytes()
            target = _resolve_contained(staging, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            report.files.append(ExtractedFile(name=rel, size=len(data),
                                              sha256=hashlib.sha256(data).hexdigest()))
            report.total_bytes += len(data)
        from whisper_lang.pkg.lockfile_v2 import hash_tree
        report.tree_sha256 = hash_tree(staging)
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(staging, dest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


# --- post-install verification -------------------------------------------------

def verify_tree(root: str | os.PathLike[str], report: ExtractionReport) -> list[str]:
    """Re-check an installed tree against its report; empty list means clean."""
    base = Path(root)
    problems: list[str] = []
    if not base.is_dir():
        return [f"installed tree is missing: {base}"]
    for entry in report.files:
        target = base / PurePosixPath(entry.name)
        if not target.is_file():
            problems.append(f"missing file: {entry.name}")
            continue
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if digest != entry.sha256:
            problems.append(f"{entry.name} checksum mismatch")
    if report.tree_sha256:
        from whisper_lang.pkg.lockfile_v2 import hash_tree
        if hash_tree(base) != report.tree_sha256:
            problems.append("tree checksum mismatch — the install changed after extraction")
    return problems


# --- self-check CLI -----------------------------------------------------------

def _build_archive(path: Path, entries: dict[str, bytes],
                   symlink: dict[str, str] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for name, target in (symlink or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, target)
    return path


def main(argv: list[str] | None = None) -> int:
    """Self-check: a clean package installs, every hostile archive is refused."""
    argv = list(sys.argv[1:] if argv is None else argv)
    results: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="whisp673-") as tmp:
        root = Path(tmp)

        good = _build_archive(root / "good.zip", {
            "whisper.toml": b'[package]\nname = "good"\nversion = "1.0.0"\nentry = "main.wh"\n',
            "main.wh": b"fn main():\n    print(1)\n",
        })
        report = extract_zip(good, root / "install" / "good")
        results["clean archive extracts"] = (
            sorted(report.names()) == ["main.wh", "whisper.toml"]
            and report.total_bytes > 0
            and report.tree_sha256.startswith("sha256:"))
        results["installed tree verifies"] = verify_tree(root / "install" / "good", report) == []

        hostile = {
            "zipslip": {"../evil.wh": b"x"},
            "nested zipslip": {"pkg/../../evil.wh": b"x"},
            "absolute": {"/etc/passwd": b"x"},
            "drive": {"C:/Windows/evil.wh": b"x"},
            "unc": {"\\\\host\\share\\evil.wh": b"x"},
            "ads": {"main.wh:hidden": b"x"},
            "device": {"CON.wh": b"x"},
            "trailing dot": {"pkg.": b"x"},
        }
        for label, entries in hostile.items():
            archive = _build_archive(root / f"{label.replace(' ', '_')}.zip", entries)
            try:
                extract_zip(archive, root / "install" / label)
            except ExtractionError as exc:
                results[f"refused {label}"] = bool(exc.problems)
            else:
                results[f"refused {label}"] = False

        link = _build_archive(root / "link.zip", {}, {"link.wh": "../../escape.wh"})
        try:
            extract_zip(link, root / "install" / "link",
                        ExtractionPolicy(allow_symlinks=True))
        except ExtractionError:
            results["refused symlink escape"] = True
        else:
            results["refused symlink escape"] = False

        bomb = _build_archive(root / "bomb.zip", {"zeros.bin": b"\0" * (2 * 1024 * 1024)})
        results["refused size bomb"] = any("ratio" in p or "limit" in p
                                           for p in preflight(bomb, ExtractionPolicy(
                                               max_file_bytes=64 * 1024)))
        results["refused oversized file"] = bool(preflight(
            bomb, ExtractionPolicy(max_file_bytes=1024)))

        leftovers = [p.name for p in (root / "install").iterdir()
                     if p.name.startswith(".whisper-")]
        results["no staging leftovers"] = leftovers == []

    for label, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if all(results.values()):
        print(PASS_TOKEN)
        return 0
    print("WHISP-673 FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
