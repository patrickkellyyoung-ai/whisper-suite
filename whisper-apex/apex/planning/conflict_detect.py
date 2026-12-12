"""APEX-089: File ownership & output conflict detector for Whisper APEX.

Parallel workers that edit the same files corrupt each other's work at
integration time - the equivalent of two agents sealing different bytes to
one path. This detector makes ownership explicit *before* integration:

  * Workers claim the paths they intend to touch (read or write, with a
    TTL). A write claim conflicts with any other worker's claim on the
    same path, on a path beneath a claimed directory, or above a claimed
    file. Read/read sharing is fine; read/write and write/write are not.
  * Claims are all-or-nothing: a multi-path claim that conflicts anywhere
    registers nothing, so a worker never holds a partial lock set.
  * Expired claims prune lazily on every operation.
  * ``detect()`` dry-runs a batch of proposals against current claims and
    against each other, without mutating anything - the pre-merge surface.
  * ``contradictory_outputs()`` compares worker output hashes per path:
    same path, different content hash, different workers = contradiction;
    same hash is a benign duplicate and is reported separately.

Paths are canonicalised inside one workspace root; anything escaping the
root is rejected outright. Thread-safe, in-memory, deterministic.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ACCESS_READ = "read"
ACCESS_WRITE = "write"
_ACCESSES = (ACCESS_READ, ACCESS_WRITE)


@dataclass(frozen=True)
class Claim:
    worker: str
    path: str  # canonical workspace-relative POSIX path
    access: str
    claimed_at: float
    expires_at: float
    seq: int


@dataclass(frozen=True)
class Conflict:
    path: str  # the proposed path that conflicts
    held_path: str  # the existing claim's path
    holder: str
    holder_access: str
    proposed_access: str
    seq: int = 0  # claim order of the existing claim

    def describe(self) -> str:
        return (
            f"{self.path}: {self.holder_access} claim by {self.holder!r} "
            f"on {self.held_path!r} conflicts with proposed {self.proposed_access}"
        )


@dataclass
class ClaimResult:
    ok: bool
    worker: str
    claimed: List[str] = field(default_factory=list)
    conflicts: List[Conflict] = field(default_factory=list)


def _overlaps(a: str, b: str) -> bool:
    """True when two canonical relative paths are equal or nested."""
    return a == b or b.startswith(a + "/") or a.startswith(b + "/")


def _access_conflicts(held: str, proposed: str) -> bool:
    if held == ACCESS_READ and proposed == ACCESS_READ:
        return False
    return True


class ConflictDetector:
    """Ownership registry for worker file claims inside one workspace."""

    def __init__(
        self,
        root: Union[str, Path],
        now_fn: Callable[[], float] = time.monotonic,
        default_ttl: float = 300.0,
    ):
        self.root = Path(root).expanduser().resolve(strict=False)
        self._now = now_fn
        self._default_ttl = float(default_ttl)
        self._lock = threading.RLock()
        self._claims: List[Claim] = []
        self._seq = 0

    # -- path handling -------------------------------------------------------
    def canonical(self, path: Union[str, Path]) -> str:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve(strict=False)
        try:
            relative = resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"path escapes workspace root: {path!r}") from exc
        return relative.as_posix()

    def _prune(self) -> None:
        now = self._now()
        self._claims = [c for c in self._claims if c.expires_at > now]

    def _conflicts_for(self, worker: str, path: str, access: str, pool: Sequence[Claim]) -> List[Conflict]:
        found = []
        for claim in pool:
            if claim.worker == worker:
                continue
            if _overlaps(claim.path, path) and _access_conflicts(claim.access, access):
                found.append(
                    Conflict(
                        path=path,
                        held_path=claim.path,
                        holder=claim.worker,
                        holder_access=claim.access,
                        proposed_access=access,
                        seq=claim.seq,
                    )
                )
        return sorted(found, key=lambda c: (c.seq, c.held_path))

    @staticmethod
    def _validate(worker: str, access: str) -> None:
        if not isinstance(worker, str) or not worker:
            raise ValueError("worker must be a non-empty string")
        if access not in _ACCESSES:
            raise ValueError(f"access must be one of {_ACCESSES}, got {access!r}")

    # -- claiming --------------------------------------------------------------
    def claim(
        self,
        worker: str,
        paths: Iterable[Union[str, Path]],
        access: str = ACCESS_WRITE,
        ttl: Optional[float] = None,
    ) -> ClaimResult:
        """Register claims for ``paths`` iff none conflict (all-or-nothing)."""
        self._validate(worker, access)
        canonical_paths = [self.canonical(p) for p in paths]
        if not canonical_paths:
            raise ValueError("paths must be non-empty")
        with self._lock:
            self._prune()
            conflicts: List[Conflict] = []
            for path in canonical_paths:
                conflicts.extend(self._conflicts_for(worker, path, access, self._claims))
            if conflicts:
                return ClaimResult(ok=False, worker=worker, conflicts=conflicts)

            now = self._now()
            expires = now + (self._default_ttl if ttl is None else float(ttl))
            registered = []
            for path in canonical_paths:
                # Same worker re-claiming renews instead of duplicating.
                self._claims = [
                    c for c in self._claims
                    if not (c.worker == worker and c.path == path)
                ]
                self._seq += 1
                self._claims.append(Claim(worker, path, access, now, expires, self._seq))
                registered.append(path)
            return ClaimResult(ok=True, worker=worker, claimed=registered)

    def detect(self, proposals: Sequence[Tuple[str, Union[str, Path], str]]) -> List[Conflict]:
        """Dry-run proposals (worker, path, access) without mutating state.

        Proposals are checked against live claims and against each other,
        in order, so a batch where two workers propose the same file
        surfaces the intra-batch conflict too.
        """
        with self._lock:
            self._prune()
            simulated = list(self._claims)
            conflicts: List[Conflict] = []
            seq = self._seq
            now = self._now()
            for worker, path, access in proposals:
                self._validate(worker, access)
                canonical = self.canonical(path)
                found = self._conflicts_for(worker, canonical, access, simulated)
                conflicts.extend(found)
                if not found:
                    seq += 1
                    simulated.append(Claim(worker, canonical, access, now, now + self._default_ttl, seq))
            return conflicts

    def release(self, worker: str, path: Optional[Union[str, Path]] = None) -> int:
        """Release one path (or all paths) held by ``worker``. Returns count."""
        with self._lock:
            self._prune()
            if path is None:
                before = len(self._claims)
                self._claims = [c for c in self._claims if c.worker != worker]
                return before - len(self._claims)
            canonical = self.canonical(path)
            before = len(self._claims)
            self._claims = [
                c for c in self._claims if not (c.worker == worker and c.path == canonical)
            ]
            return before - len(self._claims)

    def active_claims(self) -> List[Claim]:
        with self._lock:
            self._prune()
            return sorted(self._claims, key=lambda c: c.seq)

    def holders(self, path: Union[str, Path]) -> List[Claim]:
        """Live claims overlapping ``path`` (any worker)."""
        canonical = self.canonical(path)
        with self._lock:
            self._prune()
            return [c for c in self._claims if _overlaps(c.path, canonical)]

    # -- contradictory outputs ---------------------------------------------------
    def contradictory_outputs(self, outputs: Dict[str, Dict[str, str]]) -> Dict:
        """Compare per-worker {path: content_hash} outputs for contradictions.

        Returns {"contradictions": [...], "duplicates": [...]} where a
        contradiction is one path produced with different hashes by
        different workers, and a duplicate is the same hash from several
        workers (benign - wasting work, not corrupting it).
        """
        by_path: Dict[str, Dict[str, str]] = {}
        for worker, produced in outputs.items():
            for raw_path, content_hash in produced.items():
                by_path.setdefault(self.canonical(raw_path), {})[worker] = content_hash
        contradictions, duplicates = [], []
        for path, per_worker in sorted(by_path.items()):
            if len(per_worker) < 2:
                continue
            hashes = set(per_worker.values())
            entry = {"path": path, "workers": dict(sorted(per_worker.items()))}
            if len(hashes) > 1:
                contradictions.append(entry)
            else:
                duplicates.append(entry)
        return {"contradictions": contradictions, "duplicates": duplicates}


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    import tempfile

    with tempfile.TemporaryDirectory(prefix="apex089_") as tmp:
        detector = ConflictDetector(tmp)
        first = detector.claim("alice", ["src/app.py"])
        check("first write claim registers", first.ok and first.claimed == ["src/app.py"])
        second = detector.claim("bob", ["src/app.py"])
        check("overlapping write by another worker conflicts",
              not second.ok and len(second.conflicts) == 1 and second.conflicts[0].holder == "alice")
        check("failed claim registered nothing for bob", detector.release("bob") == 0)
        read_ok = detector.claim("carol", ["src/app.py"], access=ACCESS_READ)
        check("read vs held write conflicts", not read_ok.ok)
        detector.release("alice")
        read_ok = detector.claim("carol", ["src/app.py"], access=ACCESS_READ)
        check("read registers after writer releases", read_ok.ok)
        read2 = detector.claim("dave", ["src/app.py"], access=ACCESS_READ)
        check("read/read sharing is allowed", read2.ok)

        detector2 = ConflictDetector(tmp)
        detector2.claim("alice", ["src"])
        nested = detector2.claim("bob", ["src/app.py"])
        check("directory claim conflicts with nested file claim", not nested.ok)

        outputs = detector.contradictory_outputs({
            "alice": {"src/app.py": "hash-1"},
            "bob": {"src/app.py": "hash-2"},
            "carol": {"src/util.py": "hash-1"},
            "dave": {"src/util.py": "hash-1"},
        })
        check("contradictory outputs detected", len(outputs["contradictions"]) == 1)
        check("identical outputs reported as benign duplicates", len(outputs["duplicates"]) == 1)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"APEX089_CONFLICT_FAIL {failed}/{len(checks)}")
        return 1
    print(f"APEX089_CONFLICT_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
