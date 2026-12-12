"""Source availability monitor for Whisper ATLAS (ATLAS-024).

The registry stores *references* to model files, never copies. A reference is
only useful while the file it points at is still there and still the same, so
this module answers one question about a registered source, cheaply and on
demand:

    AVAILABLE  - present, readable, and matches the registered record
    MISSING    - the path no longer exists (moved, renamed, deleted)
    CHANGED    - present but drifted: size, kind, mtime, or fingerprint differs
    UNREADABLE - present but the OS refuses to let us read it (permissions)

``UNREADABLE`` is an addition to the AVAILABLE/MISSING/CHANGED trio in the
ticket title. Collapsing a permission failure into MISSING would tell the user
to go looking for a file that is sitting right there, and collapsing it into
CHANGED would invite a pointless re-register, so it gets its own state.

What is checked, in order: existence, kind (file vs directory), readability,
size, partial fingerprint (``atlas.fingerprint``: size + first/last 64 KiB
SHA-256 + shard manifest hash), and mtime.

Why mtime matters: the partial fingerprint has a documented blind spot, a
byte flipped in the unsampled middle of a multi-GB file changes neither the
size nor either sample. mtime is the only cheap signal for that edit. So
mtime drift with an otherwise identical fingerprint is *escalated*: if the
record carries a ``full_sha256`` the file is streamed through SHA-256 in
bounded chunks and the drift is either cleared (touched, content identical)
or confirmed. If the record has no full hash, the monitor cannot rule an edit
out and reports CHANGED rather than guess AVAILABLE.

Nothing here copies, moves or rewrites a weight file. The only thing the
registry sweep writes is the ``source_status`` column of ``models``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import stat as stat_mod
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

try:
    from atlas.fingerprint import (
        DEFAULT_SAMPLE_SIZE,
        FINGERPRINT_VERSION,
        canonical_path,
        fingerprint_path,
    )
except ImportError:  # run as a script: python atlas/source_monitor.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from atlas.fingerprint import (  # type: ignore  # noqa: E402
        DEFAULT_SAMPLE_SIZE,
        FINGERPRINT_VERSION,
        canonical_path,
        fingerprint_path,
    )

AVAILABLE = "AVAILABLE"
MISSING = "MISSING"
CHANGED = "CHANGED"
UNREADABLE = "UNREADABLE"
STATES = (AVAILABLE, MISSING, CHANGED, UNREADABLE)

FULL_HASH_CHUNK = 1024 * 1024  # bounded read size for the escalation hash

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Records and results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceRecord:
    """What the registry remembers about a source.

    Every field except ``path`` is optional: a check only compares what the
    record actually carries, so a registry that does not store mtimes simply
    gets no mtime check rather than a false CHANGED.
    """

    path: str
    kind: Optional[str] = None  # "file" | "dir"
    size: Optional[int] = None
    mtime_ns: Optional[int] = None  # files only
    fingerprint_id: Optional[str] = None
    full_sha256: Optional[str] = None  # files only; enables mtime escalation
    shard_mtimes: Optional[Dict[str, int]] = None  # dirs only: name -> mtime_ns
    sample_size: int = DEFAULT_SAMPLE_SIZE

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> "SourceRecord":
        fields = {k: data[k] for k in SourceRecord.__dataclass_fields__ if k in data}
        return SourceRecord(**fields)


@dataclass(frozen=True)
class SourceCheck:
    """Outcome of checking one source against its record."""

    state: str
    path: str
    reasons: tuple = ()
    size: Optional[int] = None
    mtime_ns: Optional[int] = None
    fingerprint_id: Optional[str] = None
    mtime_drift_cleared: bool = False  # touched, but full hash proved same content
    escalated_full_hash: bool = False
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.state == AVAILABLE

    def to_dict(self) -> dict:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        data["ok"] = self.ok
        return data


# ---------------------------------------------------------------------------
# Snapshotting a source into a record
# ---------------------------------------------------------------------------

def full_sha256(path: PathLike, chunk: int = FULL_HASH_CHUNK) -> str:
    """Stream a file through SHA-256 in bounded chunks (never whole in RAM)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def snapshot(
    path: PathLike,
    full_hash: bool = False,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> SourceRecord:
    """Build the record a registry should store for ``path`` right now.

    ``full_hash=True`` additionally stores a full SHA-256 for a regular file
    so a later mtime drift can be settled exactly. It reads the file once;
    leave it off for multi-GB weights if registration speed matters more.
    """
    target = Path(path)
    st = target.stat()
    fp = fingerprint_path(target, sample_size=sample_size)
    canon = canonical_path(target)
    if stat_mod.S_ISDIR(st.st_mode):
        mtimes = {name: (target / name).stat().st_mtime_ns for name in fp.shards}
        return SourceRecord(
            path=canon,
            kind="dir",
            size=fp.size,
            fingerprint_id=fp.fingerprint_id,
            shard_mtimes=mtimes,
            sample_size=sample_size,
        )
    return SourceRecord(
        path=canon,
        kind="file",
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        fingerprint_id=fp.fingerprint_id,
        full_sha256=full_sha256(target) if full_hash else None,
        sample_size=sample_size,
    )


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

def _result(state: str, record: SourceRecord, t0: float, reasons: Sequence[str], **extra) -> SourceCheck:
    return SourceCheck(
        state=state,
        path=record.path,
        reasons=tuple(reasons),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        **extra,
    )


def check_source(record: SourceRecord) -> SourceCheck:
    """Check the live source against ``record`` and return its state."""
    t0 = time.perf_counter()
    target = Path(record.path)

    # 1. existence
    try:
        st = os.stat(target)
    except (FileNotFoundError, NotADirectoryError):
        return _result(MISSING, record, t0, ["path does not exist"])
    except PermissionError as exc:
        return _result(UNREADABLE, record, t0, [f"cannot stat: {exc.strerror or exc}"])
    except OSError as exc:
        return _result(UNREADABLE, record, t0, [f"cannot stat: {exc}"])

    # 2. kind
    if stat_mod.S_ISDIR(st.st_mode):
        kind = "dir"
    elif stat_mod.S_ISREG(st.st_mode):
        kind = "file"
    else:
        return _result(CHANGED, record, t0, ["path is neither a regular file nor a directory"])
    if record.kind is not None and record.kind != kind:
        return _result(CHANGED, record, t0, [f"kind changed: {record.kind} -> {kind}"])

    # 3. readability: actually open it; os.access() lies on Windows ACLs
    try:
        if kind == "file":
            with target.open("rb"):
                pass
        else:
            with os.scandir(target):
                pass
    except PermissionError as exc:
        return _result(UNREADABLE, record, t0, [f"not readable: {exc.strerror or exc}"])
    except FileNotFoundError:
        return _result(MISSING, record, t0, ["path vanished while checking"])
    except OSError as exc:
        return _result(UNREADABLE, record, t0, [f"not readable: {exc}"])

    # 4. fingerprint (reads at most two samples per file; see atlas.fingerprint)
    try:
        fp = fingerprint_path(target, sample_size=record.sample_size)
    except PermissionError as exc:
        return _result(UNREADABLE, record, t0, [f"not readable: {exc.strerror or exc}"])
    except FileNotFoundError as exc:
        if kind == "file":
            return _result(MISSING, record, t0, ["path vanished while checking"])
        return _result(CHANGED, record, t0, [f"shard listed in manifest is missing: {exc}"])
    except (ValueError, KeyError, UnicodeDecodeError) as exc:  # includes JSONDecodeError
        return _result(CHANGED, record, t0, [f"shard manifest unreadable: {exc}"])

    size = fp.size if kind == "dir" else st.st_size
    mtime_ns = st.st_mtime_ns if kind == "file" else None
    info = dict(size=size, mtime_ns=mtime_ns, fingerprint_id=fp.fingerprint_id)

    reasons: List[str] = []
    content_drift = False

    if record.size is not None and record.size != size:
        reasons.append(f"size changed: {record.size} -> {size}")
        content_drift = True
    if record.fingerprint_id is not None and record.fingerprint_id != fp.fingerprint_id:
        reasons.append("fingerprint drift: head/tail samples or shard manifest differ")
        content_drift = True

    # 5. mtime
    mtime_drift: List[str] = []
    if kind == "file" and record.mtime_ns is not None and record.mtime_ns != mtime_ns:
        mtime_drift.append("mtime changed")
    elif kind == "dir" and record.shard_mtimes is not None:
        for name in fp.shards:
            try:
                now = (target / name).stat().st_mtime_ns
            except OSError:
                continue
            was = record.shard_mtimes.get(name)
            if was is not None and was != now:
                mtime_drift.append(f"shard mtime changed: {name}")

    cleared = False
    escalated = False
    if mtime_drift:
        if content_drift:
            reasons.extend(mtime_drift)  # already CHANGED; mtime is corroboration
        elif kind == "file" and record.full_sha256 is not None:
            # Size and samples match, so only the unsampled middle can differ.
            escalated = True
            try:
                actual = full_sha256(target)
            except PermissionError as exc:
                return _result(UNREADABLE, record, t0, [f"not readable: {exc.strerror or exc}"], **info)
            except FileNotFoundError:
                return _result(MISSING, record, t0, ["path vanished while checking"])
            if actual == record.full_sha256:
                cleared = True  # touched, content provably identical
            else:
                reasons.append("mtime changed and full SHA-256 differs (edit in unsampled region)")
        else:
            reasons.extend(mtime_drift)
            reasons.append("partial fingerprint cannot rule out an edit to the unsampled region")

    state = CHANGED if reasons else AVAILABLE
    return _result(
        state,
        record,
        t0,
        reasons,
        mtime_drift_cleared=cleared,
        escalated_full_hash=escalated,
        **info,
    )


def check_path(path: PathLike, record: Optional[SourceRecord] = None) -> SourceCheck:
    """Convenience: check ``path`` against ``record`` (or existence only)."""
    return check_source(record if record is not None else SourceRecord(path=canonical_path(path)))


# ---------------------------------------------------------------------------
# Registry sweep (registry_db schema)
# ---------------------------------------------------------------------------

def sweep_registry(db_path: str, update: bool = True) -> Dict[str, SourceCheck]:
    """Check every model in a ``registry_db`` database; return model_id -> check.

    The record is built from ``models.canonical_path`` / ``size_bytes`` and the
    ``fingerprints`` row whose ``algorithm`` is the atlas fingerprint version
    (its ``digest`` is the fingerprint id). With ``update=True`` the model's
    ``source_status`` is rewritten when it differs. Nothing else is written.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT m.id, m.canonical_path, m.size_bytes, m.source_status, f.digest "
            "FROM models m LEFT JOIN fingerprints f "
            "ON f.model_id = m.id AND f.algorithm = ? ORDER BY m.id",
            (FINGERPRINT_VERSION,),
        ).fetchall()
        results: Dict[str, SourceCheck] = {}
        for row in rows:
            record = SourceRecord(
                path=row["canonical_path"],
                size=row["size_bytes"],
                fingerprint_id=row["digest"],
            )
            result = check_source(record)
            results[row["id"]] = result
            if update and row["source_status"] != result.state:
                conn.execute(
                    "UPDATE models SET source_status = ?, "
                    "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?",
                    (result.state, row["id"]),
                )
        conn.commit()
        return results
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Permission & symlink safety validator (ATLAS-025)
#
# Answers "is it safe to open this path at all?" before any code touches a
# registered reference.  Never raises, whatever the input.
#
#   SAFE               resolves inside an allowed root, exists, and is readable
#   INVALID            malformed, missing, a broken symlink/junction, or a loop
#   PERMISSION_DENIED  exists but the OS refuses to let this process read it
#   OUTSIDE_ROOT       resolves (after following every link and "..") outside
#                      every allowed root: traversal or link escape
#
# Containment is judged first, on the fully resolved path, so a traversal to a
# file that does not exist is still OUTSIDE_ROOT.  A *dangling link* is the one
# exception: it is INVALID outright, because its target is gone and where it
# used to point is not a meaningful verdict.
#
# allowed_roots: None = unrestricted; [] = nothing allowed; [r1, ...] = any.
# ---------------------------------------------------------------------------

SAFETY_PASS_TOKEN = "ATLAS-025-SOURCE-SAFETY-OK"


class SafetyStatus(str, Enum):
    SAFE = "SAFE"
    INVALID = "INVALID"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    OUTSIDE_ROOT = "OUTSIDE_ROOT"


@dataclass(frozen=True)
class SafetyResult:
    status: SafetyStatus
    path: str            # exactly what the caller passed in (stringified)
    resolved: str        # fully resolved path, or "" when it could not be resolved
    reason: str          # human-readable explanation; always non-empty
    is_link: bool = False  # the supplied path itself is a symlink or junction

    @property
    def ok(self) -> bool:
        return self.status is SafetyStatus.SAFE

    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "path": self.path,
            "resolved": self.resolved,
            "reason": self.reason,
            "is_link": self.is_link,
            "ok": self.ok,
        }


def _is_link(path: str) -> bool:
    """True for symlinks and Windows directory junctions (no privilege needed)."""
    try:
        if os.path.islink(path):
            return True
        isjunction = getattr(os.path, "isjunction", None)
        return bool(isjunction and isjunction(path))
    except (OSError, ValueError):
        return False


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def _inside(resolved: str, root: str) -> bool:
    """Component-wise containment (so /data/models2 is NOT inside /data/models)."""
    try:
        return os.path.commonpath([_norm(resolved), _norm(root)]) == _norm(root)
    except ValueError:  # different drives, or mixed absolute/relative
        return False


def _resolve_roots(allowed_roots: Optional[Iterable]) -> Optional[list]:
    if allowed_roots is None:
        return None
    roots = []
    for r in allowed_roots:
        try:
            roots.append(os.path.realpath(os.fspath(r)))
        except (TypeError, ValueError, OSError):
            continue  # an unusable root can never grant access
    return roots


def validate_source_path(path, allowed_roots: Optional[Sequence] = None, *,
                         check_readable: bool = True) -> SafetyResult:
    """Classify ``path``; never raises for any input."""
    try:
        raw = os.fspath(path)
    except TypeError:
        return SafetyResult(SafetyStatus.INVALID, repr(path), "",
                            "path is not a str/bytes/PathLike")
    if isinstance(raw, bytes):
        try:
            raw = os.fsdecode(raw)
        except (UnicodeError, ValueError):
            return SafetyResult(SafetyStatus.INVALID, repr(path), "", "undecodable bytes path")
    if not raw.strip():
        return SafetyResult(SafetyStatus.INVALID, raw, "", "empty path")
    if "\x00" in raw:
        return SafetyResult(SafetyStatus.INVALID, raw.replace("\x00", "\\x00"), "",
                            "path contains a NUL byte")

    link = _is_link(raw)

    # 0. A dangling link is INVALID outright (see section header).
    if link and not os.path.exists(raw):
        return SafetyResult(SafetyStatus.INVALID, raw, "",
                            "broken link: target does not exist (or link loop)", True)

    # 1. Resolve without requiring existence, so containment can be judged first.
    try:
        resolved = os.path.realpath(raw)
    except (OSError, ValueError, RuntimeError) as exc:
        return SafetyResult(SafetyStatus.INVALID, raw, "",
                            f"path cannot be resolved: {exc}", link)

    # 2. Containment.
    roots = _resolve_roots(allowed_roots)
    if roots is not None and not any(_inside(resolved, r) for r in roots):
        why = "resolves outside every allowed root"
        if link:
            why = "link target escapes every allowed root"
        elif ".." in raw.replace("\\", "/").split("/"):
            why = "directory traversal resolves outside every allowed root"
        return SafetyResult(SafetyStatus.OUTSIDE_ROOT, raw, resolved, why, link)

    # 3. Existence, including broken links and loops (strict resolution).
    try:
        strict = os.path.realpath(raw, strict=True)
    except FileNotFoundError:
        return SafetyResult(SafetyStatus.INVALID, raw, resolved, "path does not exist", link)
    except PermissionError as exc:
        return SafetyResult(SafetyStatus.PERMISSION_DENIED, raw, resolved,
                            f"permission denied while resolving: {exc}", link)
    except (OSError, ValueError, RuntimeError) as exc:
        return SafetyResult(SafetyStatus.INVALID, raw, resolved,
                            f"unresolvable (link loop or bad path): {exc}", link)

    # 4. Readability, tested by actually opening -- os.access lies on Windows.
    if check_readable:
        try:
            if os.path.isdir(strict):
                with os.scandir(strict):
                    pass
            else:
                with open(strict, "rb") as fh:
                    fh.read(1)
        except PermissionError as exc:
            return SafetyResult(SafetyStatus.PERMISSION_DENIED, raw, strict,
                                f"not readable: {exc}", link)
        except FileNotFoundError:
            return SafetyResult(SafetyStatus.INVALID, raw, strict,
                                "path vanished while being checked", link)
        except OSError as exc:
            return SafetyResult(SafetyStatus.INVALID, raw, strict,
                                f"cannot be opened: {exc}", link)

    return SafetyResult(SafetyStatus.SAFE, raw, strict, "exists, readable, inside allowed roots", link)


def format_safety_table(results: Iterable[SafetyResult]) -> str:
    rows = [("STATUS", "PATH", "REASON")] + [(r.status.value, r.path, r.reason) for r in results]
    w0 = max(len(r[0]) for r in rows)
    w1 = max(len(r[1]) for r in rows)
    return "\n".join(f"{a:<{w0}}  {b:<{w1}}  {c}" for a, b, c in rows)


def _make_link(target: str, link: str) -> Optional[str]:
    """Create a real symlink, else a real Windows junction. Returns kind or None."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return "symlink"
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        import subprocess
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", link, target],
                              capture_output=True, text=True)
        if proc.returncode == 0:
            return "junction"
    return None


def _safety_selftest() -> int:
    """Exercise every verdict against real files in a throwaway directory."""
    base = tempfile.mkdtemp(prefix="atlas025_")
    failures = []
    try:
        root = os.path.join(base, "models")
        outside = os.path.join(base, "elsewhere")
        os.makedirs(root)
        os.makedirs(outside)
        good = os.path.join(root, "m.gguf")
        with open(good, "wb") as fh:
            fh.write(b"GGUF")
        secret = os.path.join(outside, "secret.bin")
        with open(secret, "wb") as fh:
            fh.write(b"x")

        def expect(label, res, want):
            print(f"  {label:<34} -> {res.status.value:<17} {res.reason}")
            if res.status is not want:
                failures.append(f"{label}: wanted {want.value}, got {res.status.value}")

        print("source safety self-test")
        expect("file inside root", validate_source_path(good, [root]), SafetyStatus.SAFE)
        expect("missing file", validate_source_path(os.path.join(root, "nope.gguf"), [root]),
               SafetyStatus.INVALID)
        expect("traversal via ..",
               validate_source_path(os.path.join(root, "..", "elsewhere", "secret.bin"), [root]),
               SafetyStatus.OUTSIDE_ROOT)
        expect("sibling prefix dir", validate_source_path(secret, [root]), SafetyStatus.OUTSIDE_ROOT)

        broken_target = os.path.join(base, "gone")
        os.makedirs(broken_target)
        broken = os.path.join(root, "broken_link")
        kind = _make_link(broken_target, broken)
        if kind:
            os.rmdir(broken_target)
            expect(f"broken {kind}", validate_source_path(broken, [root]), SafetyStatus.INVALID)
        else:
            print("  (no link creation available on this host; link cases skipped)")
        esc = os.path.join(root, "escape_link")
        if _make_link(outside, esc):
            expect("link escaping root", validate_source_path(esc, [root]), SafetyStatus.OUTSIDE_ROOT)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if failures:
        print("FAIL:", "; ".join(failures))
        return 1
    print(SAFETY_PASS_TOKEN)
    return 0


def safety_main(argv: Sequence[str]) -> int:
    """``safety [PATH ...] [--root DIR ...] [--json]``; no PATH runs the safety self-test."""
    ap = argparse.ArgumentParser(prog="source_monitor.py safety",
                                 description="Validate model source paths for safety")
    ap.add_argument("paths", nargs="*", help="paths to validate; none runs the self-test")
    ap.add_argument("--root", action="append", default=None, help="allowed root (repeatable)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = ap.parse_args(list(argv))
    if not args.paths:
        return _safety_selftest()
    results = [validate_source_path(p, args.root) for p in args.paths]
    print(json.dumps([r.to_dict() for r in results], indent=2) if args.json
          else format_safety_table(results))
    return 0 if all(r.ok for r in results) else 1


# ---------------------------------------------------------------------------
# CLI / self-check
# ---------------------------------------------------------------------------

def _self_check() -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    with tempfile.TemporaryDirectory(prefix="atlas_mon_") as tmp:
        root = Path(tmp)
        blob = root / "model.gguf"
        blob.write_bytes((bytes(range(256)) * 4096) * 2)  # 2 MiB
        rec = snapshot(blob, full_hash=True)

        check("untouched fixture is AVAILABLE", check_source(rec).state == AVAILABLE)

        moved = root / "moved.gguf"
        blob.rename(moved)
        check("moved fixture is MISSING", check_source(rec).state == MISSING)
        moved.rename(blob)
        check("moved back is AVAILABLE again", check_source(rec).state == AVAILABLE)

        data = bytearray(blob.read_bytes())
        data[0] ^= 0xFF
        blob.write_bytes(bytes(data))
        res = check_source(rec)
        check("head byte edit is CHANGED", res.state == CHANGED)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        failed += 0 if ok else 1
    if failed:
        print(f"ATLAS024_SOURCE_MONITOR_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS024_SOURCE_MONITOR_OK {len(checks)}/{len(checks)}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``snapshot <path> [--full]`` | ``check <record.json>`` | no args = self-check."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        # Both self-checks run; each prints its own pass token (ATLAS-024, ATLAS-025).
        return _self_check() | _safety_selftest()
    if args[0] == "safety":
        return safety_main(args[1:])
    if args[0] == "snapshot" and len(args) >= 2:
        print(json.dumps(snapshot(args[1], full_hash="--full" in args[2:]).to_dict(), indent=2))
        return 0
    if args[0] == "check" and len(args) == 2:
        record = SourceRecord.from_dict(json.loads(Path(args[1]).read_text(encoding="utf-8")))
        result = check_source(record)
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.ok else 2
    print("usage: source_monitor.py [snapshot <path> [--full] | check <record.json> | "
          "safety [PATH ... --root DIR --json]]", file=sys.stderr)
    return 64


if __name__ == "__main__":
    raise SystemExit(main())
