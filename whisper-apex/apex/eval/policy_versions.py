"""APEX-123: prompt & policy version registry.

The version-tracking spine for evaluation and self-improvement: every prompt (text) and policy
(a JSON object of settings) is stored as an immutable, content-addressed, hash-chained version, one
version is "active" at a time, switching/rolling back is an auditable append-only log, and every task
can be bound to the exact versions it ran under so an outcome can be attributed to them later.

Guarantees (all enforced by SQLite triggers/constraints or by ``verify()``, and tested):

* **Immutable.**  ``UPDATE`` and ``DELETE`` on versions, activations and bindings are rejected by
  database triggers, so even a buggy caller using raw SQL cannot rewrite history.
* **Tamper-evident.**  Each version stores ``sha256(content)`` and a chain hash over its predecessor;
  ``verify()`` recomputes everything and names the exact version that no longer matches, or that went
  missing from the sequence.
* **Content-addressed, no spurious versions.**  Policies are stored as canonical JSON (sorted keys), so
  key order never creates a version; CRLF is normalised to LF in prompts; registering content identical
  to the latest version is a no-op that returns that version.
* **Race-safe.**  Version numbers are assigned inside ``BEGIN IMMEDIATE`` so concurrent writers on the
  same file get distinct, contiguous numbers.
* **Reversible.**  ``activate`` appends to a log and ``rollback`` re-activates the previously active
  version; nothing is ever deleted.

Kinds: ``"prompt"`` (non-empty text) and ``"policy"`` (a JSON object, no NaN/Infinity, no non-string keys).
Names: ``[a-z0-9][a-z0-9._/-]{0,127}``.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
import sqlite3
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.contracts import ApexError, utc_now  # noqa: E402

PASS_TOKEN = "APEX-123 PASS"
KINDS = ("prompt", "policy")
MAX_CONTENT_BYTES = 1024 * 1024
_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._/-]{0,127}")
_MIN_DIGEST_PREFIX = 8


class PolicyRegistryError(ApexError):
    def __init__(self, code: str, message: str):
        super().__init__(code, message, recoverable=True)


@dataclass(frozen=True)
class PolicyVersion:
    kind: str
    name: str
    version: int
    digest: str
    content: str
    parent_version: Optional[int]
    author: str
    note: str
    created_at: str
    chain: str

    @property
    def value(self) -> Any:
        """Parsed policy object for ``policy`` versions, the text for ``prompt`` versions."""
        return json.loads(self.content) if self.kind == "policy" else self.content

    @property
    def ref(self) -> str:
        return f"{self.kind}:{self.name}@{self.version}"


@dataclass
class VerifyReport:
    ok: bool
    checked: int = 0
    problems: list = field(default_factory=list)


@dataclass(frozen=True)
class Activation:
    kind: str
    name: str
    version: int
    actor: str
    reason: str
    created_at: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('prompt','policy')),
    name TEXT NOT NULL,
    version INTEGER NOT NULL CHECK (version >= 1),
    digest TEXT NOT NULL,
    content TEXT NOT NULL,
    parent_version INTEGER,
    author TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    chain TEXT NOT NULL,
    UNIQUE (kind, name, version)
);
CREATE INDEX IF NOT EXISTS idx_versions_digest ON versions(digest);
CREATE TABLE IF NOT EXISTS activations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
    actor TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL,
    FOREIGN KEY (kind, name, version) REFERENCES versions(kind, name, version)
);
CREATE TABLE IF NOT EXISTS bindings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    kind TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (task_id, kind, name),
    FOREIGN KEY (kind, name, version) REFERENCES versions(kind, name, version)
);
"""
_IMMUTABLE = ("versions", "activations", "bindings")


def _triggers() -> str:
    out = []
    for t in _IMMUTABLE:
        for op in ("UPDATE", "DELETE"):
            out.append(f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} BEFORE {op} ON {t} "
                       f"BEGIN SELECT RAISE(ABORT, '{t} are immutable (append-only)'); END;")
    return "\n".join(out)


# --------------------------------------------------------------------------- canonicalisation
def check_kind(kind: Any) -> str:
    if kind not in KINDS:
        raise PolicyRegistryError("POLICY_BAD_KIND", f"kind must be one of {KINDS}, got {kind!r}")
    return kind


def check_name(name: Any) -> str:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise PolicyRegistryError("POLICY_BAD_NAME", f"name must match {_NAME_RE.pattern}, got {name!r}")
    return name


def _reject_non_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise PolicyRegistryError("POLICY_BAD_CONTENT", f"non-finite number at {path}")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise PolicyRegistryError("POLICY_BAD_CONTENT", f"non-string key {k!r} at {path}")
            _reject_non_finite(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _reject_non_finite(v, f"{path}[{i}]")


def canonical_content(kind: str, content: Any) -> str:
    """The exact text that is stored and hashed for ``content``."""
    check_kind(kind)
    if kind == "prompt":
        if not isinstance(content, str):
            raise PolicyRegistryError("POLICY_BAD_CONTENT", f"a prompt must be text, got {type(content).__name__}")
        text = content.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            raise PolicyRegistryError("POLICY_BAD_CONTENT", "prompt is empty")
        if "\x00" in text:
            raise PolicyRegistryError("POLICY_BAD_CONTENT", "prompt contains a NUL byte")
    else:
        obj = json.loads(content) if isinstance(content, (str, bytes)) else content
        if not isinstance(obj, dict) or not obj:
            raise PolicyRegistryError("POLICY_BAD_CONTENT", "a policy must be a non-empty JSON object")
        _reject_non_finite(obj)
        try:
            text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise PolicyRegistryError("POLICY_BAD_CONTENT", f"policy is not JSON-serialisable: {exc}") from exc
    if len(text.encode("utf-8")) > MAX_CONTENT_BYTES:
        raise PolicyRegistryError("POLICY_BAD_CONTENT", f"content exceeds {MAX_CONTENT_BYTES} bytes")
    return text


def digest_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chain_of(kind: str, name: str, version: int, digest: str, prev_chain: str) -> str:
    return hashlib.sha256(f"{kind}\0{name}\0{version}\0{digest}\0{prev_chain}".encode("utf-8")).hexdigest()


def _row_to_version(r: sqlite3.Row) -> PolicyVersion:
    return PolicyVersion(r["kind"], r["name"], r["version"], r["digest"], r["content"], r["parent_version"],
                         r["author"], r["note"], r["created_at"], r["chain"])


def _flatten(obj: Any, prefix: str = "") -> dict:
    if isinstance(obj, dict) and obj:
        out = {}
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else k))
        return out
    return {prefix: obj}


# --------------------------------------------------------------------------- registry
class PolicyRegistry:
    def __init__(self, db_path: "str | Path" = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = sqlite3.connect(self.db_path, timeout=30.0,
                                                                   isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_database()

    def _init_database(self) -> None:
        """Enable WAL and create the schema, tolerating several processes opening a new file at once.

        Changing the journal mode needs an exclusive lock that SQLite's busy timeout does not always wait
        for, so lock contention is retried.  If WAL still cannot be enabled the registry works correctly
        under the default rollback journal (WAL is only a concurrency optimisation).
        """
        import time
        db = self._conn
        for attempt in range(200):
            try:
                if self.db_path != ":memory:" and db.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                    try:
                        db.execute("PRAGMA journal_mode=WAL")
                    except sqlite3.OperationalError as exc:
                        if "locked" not in str(exc).lower() or attempt >= 150:
                            pass  # keep going under the default journal
                        else:
                            raise
                db.executescript(_SCHEMA + _triggers())
                return
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                    raise
                time.sleep(0.05)
        raise PolicyRegistryError("POLICY_DB_BUSY", f"could not initialise {self.db_path}: database stayed locked")

    # -- lifecycle
    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            raise PolicyRegistryError("POLICY_CLOSED", "registry is closed")
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "PolicyRegistry":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # -- writing versions
    def register(self, kind: str, name: str, content: Any, *, author: str = "unknown", note: str = "") -> PolicyVersion:
        """Store ``content`` as the next version of ``kind:name`` (or return the latest if identical)."""
        check_kind(kind)
        check_name(name)
        text = canonical_content(kind, content)
        if not isinstance(author, str) or not author.strip() or "\x00" in author:
            raise PolicyRegistryError("POLICY_BAD_AUTHOR", f"author must be a non-empty string, got {author!r}")
        if not isinstance(note, str) or "\x00" in note:
            raise PolicyRegistryError("POLICY_BAD_NOTE", "note must be text without NUL bytes")
        digest = digest_of(text)
        with self._lock:
            db = self._db()
            db.execute("BEGIN IMMEDIATE")  # serialises version assignment across threads AND processes
            try:
                latest = db.execute("SELECT * FROM versions WHERE kind=? AND name=? ORDER BY version DESC LIMIT 1",
                                    (kind, name)).fetchone()
                if latest is not None and latest["digest"] == digest:
                    db.execute("COMMIT")
                    return _row_to_version(latest)
                version = (latest["version"] + 1) if latest else 1
                prev_chain = latest["chain"] if latest else ""
                chain = chain_of(kind, name, version, digest, prev_chain)
                db.execute(
                    "INSERT INTO versions (kind,name,version,digest,content,parent_version,author,note,created_at,chain)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (kind, name, version, digest, text, latest["version"] if latest else None,
                     author.strip(), note, utc_now(), chain))
                row = db.execute("SELECT * FROM versions WHERE kind=? AND name=? AND version=?",
                                 (kind, name, version)).fetchone()
                db.execute("COMMIT")
                return _row_to_version(row)
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    # -- reading versions
    def get(self, kind: str, name: str, version: Optional[int] = None) -> PolicyVersion:
        check_kind(kind)
        check_name(name)
        with self._lock:
            db = self._db()
            if version is None:
                row = db.execute("SELECT * FROM versions WHERE kind=? AND name=? ORDER BY version DESC LIMIT 1",
                                 (kind, name)).fetchone()
            else:
                if isinstance(version, bool) or not isinstance(version, int) or version < 1:
                    raise PolicyRegistryError("POLICY_BAD_VERSION", f"version must be a positive integer, got {version!r}")
                row = db.execute("SELECT * FROM versions WHERE kind=? AND name=? AND version=?",
                                 (kind, name, version)).fetchone()
        if row is None:
            raise PolicyRegistryError("POLICY_NOT_FOUND", f"no such version: {kind}:{name}" + (f"@{version}" if version else ""))
        return _row_to_version(row)

    def history(self, kind: str, name: str) -> list:
        check_kind(kind)
        check_name(name)
        with self._lock:
            rows = self._db().execute("SELECT * FROM versions WHERE kind=? AND name=? ORDER BY version",
                                      (kind, name)).fetchall()
        return [_row_to_version(r) for r in rows]

    def names(self, kind: str) -> list:
        check_kind(kind)
        with self._lock:
            rows = self._db().execute("SELECT DISTINCT name FROM versions WHERE kind=? ORDER BY name", (kind,)).fetchall()
        return [r["name"] for r in rows]

    def get_by_digest(self, prefix: str) -> PolicyVersion:
        """Resolve a unique digest prefix (>= 8 hex chars) to a version."""
        if not isinstance(prefix, str) or not re.fullmatch(r"[0-9a-f]{%d,64}" % _MIN_DIGEST_PREFIX, prefix):
            raise PolicyRegistryError("POLICY_BAD_DIGEST", f"digest prefix must be >= {_MIN_DIGEST_PREFIX} lowercase hex chars")
        with self._lock:
            rows = self._db().execute("SELECT * FROM versions WHERE digest LIKE ? ORDER BY kind,name,version",
                                      (prefix + "%",)).fetchall()
        if not rows:
            raise PolicyRegistryError("POLICY_NOT_FOUND", f"no version with digest {prefix}")
        distinct = {r["digest"] for r in rows}
        if len(distinct) > 1:
            raise PolicyRegistryError("POLICY_AMBIGUOUS", f"digest prefix {prefix} matches {len(distinct)} different contents")
        return _row_to_version(rows[0])  # same content registered under several names: first, deterministically

    # -- activation
    def activate(self, kind: str, name: str, version: int, *, actor: str, reason: str = "") -> Activation:
        target = self.get(kind, name, version)
        if not isinstance(actor, str) or not actor.strip():
            raise PolicyRegistryError("POLICY_BAD_ACTOR", "activation needs a non-empty actor")
        with self._lock:
            db = self._db()
            now = utc_now()
            db.execute("INSERT INTO activations (kind,name,version,actor,reason,created_at) VALUES (?,?,?,?,?,?)",
                       (kind, name, target.version, actor.strip(), reason, now))
        return Activation(kind, name, target.version, actor.strip(), reason, now)

    def active(self, kind: str, name: str) -> Optional[PolicyVersion]:
        check_kind(kind)
        check_name(name)
        with self._lock:
            row = self._db().execute("SELECT version FROM activations WHERE kind=? AND name=? ORDER BY id DESC LIMIT 1",
                                     (kind, name)).fetchone()
        return self.get(kind, name, row["version"]) if row else None

    def activation_log(self, kind: str, name: str) -> list:
        check_kind(kind)
        check_name(name)
        with self._lock:
            rows = self._db().execute("SELECT * FROM activations WHERE kind=? AND name=? ORDER BY id",
                                      (kind, name)).fetchall()
        return [Activation(r["kind"], r["name"], r["version"], r["actor"], r["reason"], r["created_at"]) for r in rows]

    def rollback(self, kind: str, name: str, *, actor: str, reason: str = "rollback") -> PolicyVersion:
        """Re-activate the version that was active before the current one."""
        log = self.activation_log(kind, name)
        if not log:
            raise PolicyRegistryError("POLICY_NOTHING_ACTIVE", f"{kind}:{name} has never been activated")
        current = log[-1].version
        previous = next((a.version for a in reversed(log[:-1]) if a.version != current), None)
        if previous is None:
            raise PolicyRegistryError("POLICY_NO_PREVIOUS", f"{kind}:{name} has no earlier active version to return to")
        self.activate(kind, name, previous, actor=actor, reason=reason)
        return self.get(kind, name, previous)

    # -- task attribution
    def bind_task(self, task_id: str, versions: Iterable[PolicyVersion]) -> list:
        """Record exactly which versions a task ran under (one version per kind:name per task)."""
        if not isinstance(task_id, str) or not task_id.strip() or "\x00" in task_id:
            raise PolicyRegistryError("POLICY_BAD_TASK", f"invalid task id: {task_id!r}")
        refs = []
        with self._lock:
            db = self._db()
            db.execute("BEGIN IMMEDIATE")
            try:
                for v in versions:
                    exists = db.execute("SELECT digest FROM versions WHERE kind=? AND name=? AND version=?",
                                        (v.kind, v.name, v.version)).fetchone()
                    if exists is None or exists["digest"] != v.digest:
                        raise PolicyRegistryError("POLICY_NOT_FOUND", f"cannot bind unknown version {v.ref}")
                    prior = db.execute("SELECT version FROM bindings WHERE task_id=? AND kind=? AND name=?",
                                       (task_id, v.kind, v.name)).fetchone()
                    if prior is not None:
                        if prior["version"] != v.version:
                            raise PolicyRegistryError("POLICY_CONFLICT",
                                                      f"task {task_id} is already bound to {v.kind}:{v.name}@{prior['version']}")
                        refs.append(v.ref)
                        continue
                    db.execute("INSERT INTO bindings (task_id,kind,name,version,created_at) VALUES (?,?,?,?,?)",
                               (task_id, v.kind, v.name, v.version, utc_now()))
                    refs.append(v.ref)
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return refs

    def bindings(self, task_id: str) -> list:
        with self._lock:
            rows = self._db().execute("SELECT * FROM bindings WHERE task_id=? ORDER BY kind,name", (task_id,)).fetchall()
        return [self.get(r["kind"], r["name"], r["version"]) for r in rows]

    def tasks_for(self, kind: str, name: str, version: int) -> list:
        self.get(kind, name, version)
        with self._lock:
            rows = self._db().execute("SELECT task_id FROM bindings WHERE kind=? AND name=? AND version=? ORDER BY id",
                                      (kind, name, version)).fetchall()
        return [r["task_id"] for r in rows]

    # -- comparison and integrity
    def diff(self, kind: str, name: str, a: int, b: int) -> dict:
        va, vb = self.get(kind, name, a), self.get(kind, name, b)
        if kind == "prompt":
            lines = list(difflib.unified_diff(va.content.splitlines(), vb.content.splitlines(),
                                              f"{name}@{a}", f"{name}@{b}", lineterm=""))
            return {"kind": kind, "from": a, "to": b, "identical": va.digest == vb.digest, "unified": "\n".join(lines),
                    "added_lines": sum(1 for x in lines if x.startswith("+") and not x.startswith("+++")),
                    "removed_lines": sum(1 for x in lines if x.startswith("-") and not x.startswith("---"))}
        fa, fb = _flatten(va.value), _flatten(vb.value)
        return {"kind": kind, "from": a, "to": b, "identical": va.digest == vb.digest,
                "added": {k: fb[k] for k in sorted(fb.keys() - fa.keys())},
                "removed": {k: fa[k] for k in sorted(fa.keys() - fb.keys())},
                "changed": {k: {"from": fa[k], "to": fb[k]} for k in sorted(fa.keys() & fb.keys()) if fa[k] != fb[k]}}

    def verify(self) -> VerifyReport:
        """Recompute every digest and chain hash; report each version that no longer matches."""
        rep = VerifyReport(True)
        with self._lock:
            rows = self._db().execute("SELECT * FROM versions ORDER BY kind, name, version").fetchall()
        groups: dict = {}
        for r in rows:
            groups.setdefault((r["kind"], r["name"]), []).append(r)
        for (kind, name), rs in groups.items():
            prev_chain, expected = "", 1
            for r in rs:
                rep.checked += 1
                ref = f"{kind}:{name}@{r['version']}"
                if r["version"] != expected:
                    rep.problems.append(f"{ref}: sequence gap (expected version {expected})")
                    expected = r["version"]
                if digest_of(r["content"]) != r["digest"]:
                    rep.problems.append(f"{ref}: content does not match its digest")
                if chain_of(kind, name, r["version"], r["digest"], prev_chain) != r["chain"]:
                    rep.problems.append(f"{ref}: chain hash broken")
                prev_chain, expected = r["chain"], expected + 1
        rep.ok = not rep.problems
        return rep


def main(argv: Optional[list] = None) -> int:
    with tempfile.TemporaryDirectory(prefix="apex123_") as tmp:
        db = Path(tmp) / "policies.db"
        with PolicyRegistry(db) as reg:
            v1 = reg.register("prompt", "planner/system", "You are the planner.\nBe brief.", author="cherry", note="initial")
            v2 = reg.register("prompt", "planner/system", "You are the planner.\nBe brief and verify.", author="cherry")
            assert reg.register("prompt", "planner/system", "You are the planner.\r\nBe brief and verify.").version == 2
            p1 = reg.register("policy", "budget", {"max_tokens": 4000, "retries": 2})
            assert reg.register("policy", "budget", {"retries": 2, "max_tokens": 4000}).version == 1  # key order is not a change
            reg.activate("prompt", "planner/system", 1, actor="cherry", reason="baseline")
            reg.activate("prompt", "planner/system", 2, actor="cherry", reason="experiment")
            assert reg.rollback("prompt", "planner/system", actor="cherry").version == 1
            reg.bind_task("T-1", [reg.active("prompt", "planner/system"), p1])
            assert reg.verify().ok
        with PolicyRegistry(db) as again:  # persistence across reopen
            assert again.get("prompt", "planner/system").version == 2
            assert again.active("prompt", "planner/system").version == 1
            assert [v.ref for v in again.bindings("T-1")] == ["policy:budget@1", "prompt:planner/system@1"]
            raw = sqlite3.connect(str(db))
            try:
                raw.execute("DELETE FROM versions")
                raise AssertionError("history was deletable")
            except sqlite3.DatabaseError as exc:
                assert "immutable" in str(exc)
            finally:
                raw.close()
            print(f"versions: prompt planner/system v{v2.version}, policy budget v{p1.version}; "
                  f"active planner/system = v{again.active('prompt', 'planner/system').version} (after rollback)")
            print(f"diff: {again.diff('prompt', 'planner/system', 1, 2)['added_lines']} line(s) added; chain verified")
    print(f"{PASS_TOKEN}: immutable hash-chained prompt/policy versions with activation, rollback and task binding")
    return 0


if __name__ == "__main__":
    sys.exit(main())
