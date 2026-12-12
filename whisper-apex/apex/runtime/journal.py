"""Durable execution journal for Whisper APEX (APEX-096).

An append-only, hash-chained write-ahead log of everything an agent run *does*,
so a crashed or interrupted run can be resumed (APEX-097) without repeating
work or losing state. One file holds any number of runs.

Record format (one JSON object per line, UTF-8)::

    {"v":1,"seq":N,"run":"...","type":"STEP_COMPLETED","ts":"...","data":{...},
     "prev":"<sha256 of previous record>","hash":"<sha256 of this record>"}

Guarantees
----------
* **Tamper / corruption evidence** - every record carries the SHA-256 of its
  predecessor, so :meth:`ExecutionJournal.verify` detects any edited,
  reordered, dropped or inserted record.
* **Crash safety** - each record is written with a single ``write`` and (per the
  ``fsync`` policy) flushed to stable storage before ``append`` returns; a
  record acknowledged under ``fsync="always"`` survives a hard kill. A *torn
  tail* (power loss or ``kill -9`` mid-write) is detected and truncated on
  open; damage followed by valid records is real corruption and raises.
* **Single writer** - an OS file lock (released automatically if the process
  dies) stops two processes interleaving appends; readers open ``read_only``.
* **Exactly-once steps** - :meth:`run_step` journals ``STEP_STARTED``, runs the
  callable, journals ``STEP_COMPLETED``/``STEP_FAILED``, and with an
  ``idempotency_key`` returns the stored result instead of re-running work that
  already completed (even in an earlier process).
* **Resume data** - :meth:`resume_plan` reports the last checkpoint, the steps
  completed since it, and the steps left *in flight* by the interruption.
* **Bounded growth** - :meth:`compact` rewrites the log atomically, dropping
  finished runs and everything before each active run's latest checkpoint.

Pass token for the self-check: ``APEX-096 PASS``.
"""
from __future__ import annotations

import bisect
import dataclasses
import enum
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence, Union

from apex.contracts import ApexError, utc_now

__all__ = [
    "ExecutionJournal", "JournalRecord", "StepInfo", "RunSummary", "ResumePlan", "VerifyReport",
    "JournalError", "JournalCorruptionError", "JournalLockedError", "JournalStateError",
    "RECORD_TYPES", "GENESIS_HASH", "main",
]

PASS_TOKEN = "APEX-096 PASS"
VERSION = 1
GENESIS_HASH = "0" * 64
MAX_RECORD_BYTES = 1_048_576

RUN_STARTED = "RUN_STARTED"
RUN_RESUMED = "RUN_RESUMED"
STEP_STARTED = "STEP_STARTED"
STEP_COMPLETED = "STEP_COMPLETED"
STEP_FAILED = "STEP_FAILED"
CHECKPOINT = "CHECKPOINT"
STATE = "STATE"
NOTE = "NOTE"
RUN_ENDED = "RUN_ENDED"
COMPACTION = "COMPACTION"
RECORD_TYPES = (RUN_STARTED, RUN_RESUMED, STEP_STARTED, STEP_COMPLETED, STEP_FAILED, CHECKPOINT, STATE, NOTE,
                RUN_ENDED, COMPACTION)
END_STATUSES = ("COMPLETED", "FAILED", "CANCELLED")
FSYNC_POLICIES = ("always", "batch", "never")


class JournalError(ApexError):
    def __init__(self, code: str, message: str, *, recoverable: bool = False, cause: Optional[str] = None):
        super().__init__(code, message, recoverable=recoverable, cause=cause)


class JournalCorruptionError(JournalError):
    def __init__(self, message: str, *, seq: Optional[int] = None):
        super().__init__("JOURNAL_CORRUPT", message)
        self.seq = seq


class JournalLockedError(JournalError):
    def __init__(self, path: Union[str, Path]):
        super().__init__("JOURNAL_LOCKED", f"journal {path} is open for writing in another process", recoverable=True)


class JournalStateError(JournalError):
    """The operation is illegal in the run's current state (e.g. completing an unstarted step)."""

    def __init__(self, message: str):
        super().__init__("JOURNAL_STATE", message)


# --------------------------------------------------------------------------- records
def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _record_hash(body: dict) -> str:
    return hashlib.sha256(_canonical(body)).hexdigest()


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses, enums, paths and tuples to plain JSON values; reject anything else non-JSON."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise JournalError("JOURNAL_BAD_DATA", "journal data keys must be strings")
        return {k: to_jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise JournalError("JOURNAL_BAD_DATA", "NaN/Infinity cannot be journaled")
        return value
    raise JournalError("JOURNAL_BAD_DATA", f"value of type {type(value).__name__} is not journalable")


@dataclass(frozen=True)
class JournalRecord:
    seq: int
    run: str
    type: str
    ts: str
    data: dict
    prev: str
    hash: str

    def body(self) -> dict:
        return {"v": VERSION, "seq": self.seq, "run": self.run, "type": self.type, "ts": self.ts,
                "data": self.data, "prev": self.prev}

    def to_line(self) -> bytes:
        return _canonical({**self.body(), "hash": self.hash}) + b"\n"

    @classmethod
    def build(cls, seq: int, run: str, rtype: str, data: dict, prev: str, ts: Optional[str] = None) -> "JournalRecord":
        ts = ts or utc_now()
        body = {"v": VERSION, "seq": seq, "run": run, "type": rtype, "ts": ts, "data": data, "prev": prev}
        return cls(seq, run, rtype, ts, data, prev, _record_hash(body))

    @classmethod
    def parse(cls, line: bytes) -> "JournalRecord":
        """Strictly parse and hash-check one line; raises ValueError on any defect."""
        obj = json.loads(line.decode("utf-8"))
        if not isinstance(obj, dict) or obj.get("v") != VERSION:
            raise ValueError("not a version-1 journal record")
        need = {"seq": int, "run": str, "type": str, "ts": str, "data": dict, "prev": str, "hash": str}
        for key, kind in need.items():
            if not isinstance(obj.get(key), kind) or isinstance(obj.get(key), bool):
                raise ValueError(f"field {key!r} missing or mistyped")
        if obj["type"] not in RECORD_TYPES:
            raise ValueError(f"unknown record type {obj['type']!r}")
        rec = cls(obj["seq"], obj["run"], obj["type"], obj["ts"], obj["data"], obj["prev"], obj["hash"])
        if _record_hash(rec.body()) != rec.hash:
            raise ValueError("record hash mismatch")
        return rec


@dataclass
class StepInfo:
    step_id: str
    kind: str = ""
    name: str = ""
    args: dict = field(default_factory=dict)
    idempotency_key: Optional[str] = None
    status: str = "started"        # started | completed | failed
    attempts: int = 0
    started_seq: int = 0
    finished_seq: Optional[int] = None
    result: Any = None
    error: Optional[dict] = None


@dataclass
class RunSummary:
    run_id: str
    task: str = ""
    metadata: dict = field(default_factory=dict)
    status: str = "RUNNING"        # RUNNING | COMPLETED | FAILED | CANCELLED
    started_seq: int = 0
    ended_seq: Optional[int] = None
    last_seq: int = 0
    resumes: int = 0
    state: Optional[str] = None
    outcome: Any = None
    checkpoint: Optional[JournalRecord] = None
    steps: dict = field(default_factory=dict)
    order: list = field(default_factory=list)   # step ids in first-start order

    @property
    def finished(self) -> bool:
        return self.status in END_STATUSES


@dataclass
class ResumePlan:
    run_id: str
    needs_resume: bool
    status: str
    checkpoint_seq: Optional[int]
    checkpoint_label: Optional[str]
    checkpoint_state: Any
    completed_since_checkpoint: list
    in_flight: list
    failed: list
    last_seq: int
    resumes: int


@dataclass
class VerifyReport:
    ok: bool
    records: int
    last_seq: int
    head_hash: str
    error: Optional[str] = None
    error_seq: Optional[int] = None
    torn_tail_bytes: int = 0


# --------------------------------------------------------------------------- file lock
class _FileLock:
    """Non-blocking exclusive OS lock on ``<journal>.lock``; freed by the OS if the process dies."""

    def __init__(self, path: Path):
        self.path = path
        self._fh = None

    def acquire(self) -> bool:
        fh = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self._fh = fh
        return True

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None


# --------------------------------------------------------------------------- the journal
class ExecutionJournal:
    """Durable, hash-chained journal of agent execution. Thread-safe; one writer process at a time."""

    def __init__(self, path: Union[str, Path], *, fsync: str = "always", batch_size: int = 32,
                 read_only: bool = False, verify_on_open: bool = True, max_record_bytes: int = MAX_RECORD_BYTES,
                 recover_torn_tail: bool = True):
        if fsync not in FSYNC_POLICIES:
            raise ValueError(f"fsync must be one of {FSYNC_POLICIES}")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(max_record_bytes, bool) or not isinstance(max_record_bytes, int) or max_record_bytes < 256:
            raise ValueError("max_record_bytes must be an integer >= 256")
        self.path = Path(path)
        self.fsync = fsync
        self.batch_size = batch_size
        self.read_only = read_only
        self.max_record_bytes = max_record_bytes
        self.recover_torn_tail = bool(recover_torn_tail)
        self._lock = threading.RLock()
        self._fd: Optional[int] = None
        self._file_lock: Optional[_FileLock] = None
        self._unsynced = 0
        self._closed = False
        self._runs: dict = {}
        self._keys: dict = {}               # (run, key) -> step_id of the completed step
        self._offsets: list = []            # parallel to _seqs: byte offset of each record
        self._seqs: list = []
        self._last_seq = 0
        self._head = GENESIS_HASH
        self.recovered_tail_bytes = 0
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file_lock = _FileLock(self.path.with_name(self.path.name + ".lock"))
            if not self._file_lock.acquire():
                raise JournalLockedError(self.path)
        try:
            self._load(verify_on_open)
            if not read_only:
                self._fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0))
        except BaseException:
            if self._file_lock:
                self._file_lock.release()
            raise

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._fd is not None:
                    if self._unsynced and self.fsync != "never":
                        os.fsync(self._fd)
                    os.close(self._fd)
                    self._fd = None
            finally:
                if self._file_lock:
                    self._file_lock.release()

    def __enter__(self) -> "ExecutionJournal":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def last_seq(self) -> int:
        return self._last_seq

    @property
    def head_hash(self) -> str:
        return self._head

    def __len__(self) -> int:
        return len(self._seqs)

    # -------------------------------------------------------------------- loading
    def _scan(self) -> tuple:
        """-> (records, offsets, good_end, torn_bytes). Raises on corruption that is not a torn tail."""
        if not self.path.exists():
            return [], [], 0, 0
        raw = self.path.read_bytes()
        records, offsets = [], []
        pos, prev_hash, prev_seq = 0, GENESIS_HASH, 0
        bad_at: Optional[int] = None
        bad_reason = ""
        while pos < len(raw):
            nl = raw.find(b"\n", pos)
            end = len(raw) if nl < 0 else nl + 1
            line = raw[pos:end]
            ok = nl >= 0
            rec = None
            if ok:
                try:
                    rec = JournalRecord.parse(line)
                    if records and rec.prev != prev_hash:
                        raise ValueError("broken hash chain")
                    if not records:
                        if rec.type == COMPACTION:
                            if rec.seq != 0:
                                raise ValueError("a leading COMPACTION record must have seq 0")
                        elif rec.seq != 1 or rec.prev != GENESIS_HASH:
                            raise ValueError("first record must be seq 1 chained from genesis")
                    elif rec.type == COMPACTION:
                        raise ValueError("COMPACTION may only be the first record")
                    elif rec.seq <= prev_seq:
                        raise ValueError(f"sequence {rec.seq} does not follow {prev_seq}")
                except (ValueError, UnicodeDecodeError) as exc:
                    ok, bad_reason = False, str(exc)
            else:
                bad_reason = "incomplete final line"
            if not ok:
                bad_at = pos
                break
            records.append(rec)
            offsets.append(pos)
            prev_hash, prev_seq = rec.hash, rec.seq
            pos = end
        if bad_at is None:
            return records, offsets, len(raw), 0
        # Everything from the first defect to EOF must be one unusable tail; a valid record after it is corruption.
        rest = raw[bad_at:]
        for tail_line in rest.split(b"\n")[1:]:
            if not tail_line.strip(b"\x00 \r\t"):
                continue
            try:
                JournalRecord.parse(tail_line + b"\n")
            except (ValueError, UnicodeDecodeError):
                continue
            seq = records[-1].seq + 1 if records else 1
            raise JournalCorruptionError(f"{self.path.name}: {bad_reason} at record #{seq}, but valid records follow it",
                                         seq=seq)
        return records, offsets, bad_at, len(raw) - bad_at

    def _load(self, verify: bool) -> None:
        records, offsets, good_end, torn = self._scan()
        if torn and not self.recover_torn_tail:
            raise JournalCorruptionError(f"{self.path.name}: {torn} unusable bytes after record #"
                                         f"{records[-1].seq if records else 0} and recover_torn_tail is off",
                                         seq=(records[-1].seq + 1) if records else 1)
        if torn:
            self.recovered_tail_bytes = torn
            if not self.read_only:
                with open(self.path, "r+b") as fh:
                    fh.truncate(good_end)
                    fh.flush()
                    os.fsync(fh.fileno())
        for rec, off in zip(records, offsets):
            self._apply(rec)
            self._seqs.append(rec.seq)
            self._offsets.append(off)
        if records:
            self._last_seq, self._head = records[-1].seq, records[-1].hash
            if records[0].type == COMPACTION:  # sequence numbers stay globally monotonic across compactions
                carried = records[0].data.get("last_seq", 0)
                self._last_seq = max(self._last_seq, carried if isinstance(carried, int) else 0)
        if verify and records:
            report = self.verify()
            if not report.ok:
                raise JournalCorruptionError(report.error or "verification failed", seq=report.error_seq)

    # ------------------------------------------------------------------- indexing
    def _apply(self, rec: JournalRecord) -> None:
        if rec.type == COMPACTION:
            return
        run = self._runs.get(rec.run)
        data = rec.data
        if rec.type == RUN_STARTED:
            self._runs[rec.run] = RunSummary(run_id=rec.run, task=str(data.get("task", "")),
                                             metadata=dict(data.get("metadata") or {}), started_seq=rec.seq,
                                             last_seq=rec.seq, state=data.get("state"))
            return
        if run is None:  # records of a run whose start was compacted away cannot exist; ignore defensively
            return
        run.last_seq = rec.seq
        if rec.type == RUN_RESUMED:
            run.resumes += 1
        elif rec.type == STEP_STARTED:
            step = run.steps.get(data["step_id"])
            if step is None:
                step = StepInfo(step_id=data["step_id"])
                run.steps[step.step_id] = step
                run.order.append(step.step_id)
            step.kind, step.name = data.get("kind", ""), data.get("name", "")
            step.args, step.idempotency_key = data.get("args") or {}, data.get("idempotency_key")
            step.status, step.attempts, step.started_seq = "started", step.attempts + 1, rec.seq
            step.finished_seq, step.result, step.error = None, None, None
        elif rec.type == STEP_COMPLETED:
            step = run.steps.get(data["step_id"])
            if step:
                step.status, step.finished_seq, step.result = "completed", rec.seq, data.get("result")
                if step.idempotency_key:
                    self._keys[(rec.run, step.idempotency_key)] = step.step_id
        elif rec.type == STEP_FAILED:
            step = run.steps.get(data["step_id"])
            if step:
                step.status, step.finished_seq, step.error = "failed", rec.seq, data.get("error")
        elif rec.type == CHECKPOINT:
            run.checkpoint = rec
        elif rec.type == STATE:
            run.state = data.get("to")
        elif rec.type == RUN_ENDED:
            run.status, run.ended_seq, run.outcome = data["status"], rec.seq, data.get("outcome")

    # ---------------------------------------------------------------- appending
    def _require_writable(self) -> None:
        if self._closed:
            raise JournalStateError("journal is closed")
        if self.read_only or self._fd is None:
            raise JournalError("JOURNAL_READ_ONLY", "journal was opened read-only")

    def append(self, run_id: str, rtype: str, data: Optional[dict] = None) -> JournalRecord:
        """Low-level append of a validated record. Prefer the typed helpers below."""
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty string")
        if rtype not in RECORD_TYPES or rtype == COMPACTION:
            raise ValueError(f"unknown or reserved record type {rtype!r}")
        payload = to_jsonable(data or {})
        with self._lock:
            self._require_writable()
            self._check_transition(run_id, rtype, payload)
            rec = JournalRecord.build(self._last_seq + 1, run_id, rtype, payload, self._head)
            line = rec.to_line()
            if len(line) > self.max_record_bytes:
                raise JournalError("JOURNAL_RECORD_TOO_LARGE",
                                   f"record is {len(line)} bytes; the limit is {self.max_record_bytes}")
            offset = os.lseek(self._fd, 0, os.SEEK_END)
            written = os.write(self._fd, line)
            if written != len(line):  # pragma: no cover - a short write on a regular file is an I/O fault
                raise JournalError("JOURNAL_IO", f"short write: {written} of {len(line)} bytes")
            self._unsynced += 1
            if self.fsync == "always" or (self.fsync == "batch" and self._unsynced >= self.batch_size):
                os.fsync(self._fd)
                self._unsynced = 0
            self._apply(rec)
            self._seqs.append(rec.seq)
            self._offsets.append(offset)
            self._last_seq, self._head = rec.seq, rec.hash
            return rec

    def _check_transition(self, run_id: str, rtype: str, data: dict) -> None:
        run = self._runs.get(run_id)
        if rtype == RUN_STARTED:
            if run is not None:
                raise JournalStateError(f"run {run_id!r} already exists")
            return
        if run is None:
            raise JournalStateError(f"run {run_id!r} has not been started")
        if run.finished:
            raise JournalStateError(f"run {run_id!r} already ended ({run.status})")
        if rtype in (STEP_STARTED, STEP_COMPLETED, STEP_FAILED):
            sid = data.get("step_id")
            if not isinstance(sid, str) or not sid:
                raise ValueError("step records need a non-empty string step_id")
            step = run.steps.get(sid)
            if rtype == STEP_STARTED:
                if step is not None and step.status == "completed":
                    raise JournalStateError(f"step {sid!r} already completed")
            elif step is None or step.status != "started":
                raise JournalStateError(f"step {sid!r} is not in flight")
        if rtype == RUN_ENDED and data.get("status") not in END_STATUSES:
            raise ValueError(f"RUN_ENDED status must be one of {END_STATUSES}")

    def sync(self) -> None:
        """Force pending records to stable storage (for ``fsync='batch'``/``'never'``)."""
        with self._lock:
            self._require_writable()
            os.fsync(self._fd)
            self._unsynced = 0

    # ---- typed helpers
    def begin_run(self, run_id: str, task: str = "", *, metadata: Optional[dict] = None,
                  state: Any = None) -> JournalRecord:
        return self.append(run_id, RUN_STARTED, {"task": task, "metadata": metadata or {}, "state": state})

    def resume_run(self, run_id: str, *, reason: str = "") -> JournalRecord:
        return self.append(run_id, RUN_RESUMED, {"reason": reason, "from_seq": self.run(run_id).last_seq})

    def step_started(self, run_id: str, step_id: str, *, kind: str = "step", name: str = "",
                     args: Optional[dict] = None, idempotency_key: Optional[str] = None) -> JournalRecord:
        return self.append(run_id, STEP_STARTED, {"step_id": step_id, "kind": kind, "name": name or step_id,
                                                  "args": args or {}, "idempotency_key": idempotency_key})

    def step_completed(self, run_id: str, step_id: str, result: Any = None) -> JournalRecord:
        return self.append(run_id, STEP_COMPLETED, {"step_id": step_id, "result": result})

    def step_failed(self, run_id: str, step_id: str, error: Union[str, BaseException], *,
                    recoverable: bool = False) -> JournalRecord:
        info = ({"type": type(error).__name__, "message": str(error)} if isinstance(error, BaseException)
                else {"type": "Error", "message": str(error)})
        info["recoverable"] = bool(recoverable)
        return self.append(run_id, STEP_FAILED, {"step_id": step_id, "error": info})

    def checkpoint(self, run_id: str, state: Any, *, label: str = "") -> JournalRecord:
        return self.append(run_id, CHECKPOINT, {"label": label, "state": state})

    def state_change(self, run_id: str, to_state: Any, *, reason: str = "") -> JournalRecord:
        return self.append(run_id, STATE, {"from": self.run(run_id).state, "to": to_jsonable(to_state), "reason": reason})

    def note(self, run_id: str, text: str, **extra: Any) -> JournalRecord:
        return self.append(run_id, NOTE, {"text": text, **extra})

    def end_run(self, run_id: str, status: str = "COMPLETED", outcome: Any = None) -> JournalRecord:
        return self.append(run_id, RUN_ENDED, {"status": status, "outcome": outcome})

    def run_step(self, run_id: str, step_id: str, fn: Callable[[], Any], *, kind: str = "step", name: str = "",
                 args: Optional[dict] = None, idempotency_key: Optional[str] = None) -> tuple:
        """Execute ``fn`` durably -> ``(result, executed)``.

        With an ``idempotency_key`` that already completed (in this or an earlier process) the stored
        result is returned and ``fn`` is NOT called. Exceptions are journaled as ``STEP_FAILED`` and re-raised.
        """
        with self._lock:
            if idempotency_key is not None:
                done = self.completed_result(run_id, idempotency_key)
                if done is not _MISSING:
                    return done, False
            self.step_started(run_id, step_id, kind=kind, name=name, args=args, idempotency_key=idempotency_key)
        try:
            result = fn()
            result = to_jsonable(result)
        except BaseException as exc:
            with self._lock:
                self.step_failed(run_id, step_id, exc, recoverable=isinstance(exc, Exception))
            raise
        with self._lock:
            self.step_completed(run_id, step_id, result)
        return result, True

    # --------------------------------------------------------------------- queries
    def run(self, run_id: str) -> RunSummary:
        with self._lock:
            if run_id not in self._runs:
                raise JournalStateError(f"unknown run {run_id!r}")
            return self._runs[run_id]

    def runs(self, status: Optional[str] = None) -> list:
        with self._lock:
            return [r for r in self._runs.values() if status is None or r.status == status]

    def completed_result(self, run_id: str, idempotency_key: str) -> Any:
        """Stored result of the completed step carrying ``idempotency_key`` (``_MISSING`` if none)."""
        with self._lock:
            sid = self._keys.get((run_id, idempotency_key))
            if sid is None:
                return _MISSING
            return self._runs[run_id].steps[sid].result

    def has_completed(self, run_id: str, idempotency_key: str) -> bool:
        return self.completed_result(run_id, idempotency_key) is not _MISSING

    def records(self, run_id: Optional[str] = None, *, types: Optional[Sequence[str]] = None, after_seq: int = 0,
                limit: Optional[int] = None) -> Iterator[JournalRecord]:
        """Stream records in sequence order, optionally filtered; reads from disk, verifying each line."""
        with self._lock:
            # after_seq=0 means "from the beginning" - including a leading
            # COMPACTION marker at seq 0; otherwise strictly greater seqs.
            start = 0 if after_seq == 0 else bisect.bisect_right(self._seqs, after_seq)
            offset = self._offsets[start] if start < len(self._offsets) else None
            stop_at = self._offsets[-1] if self._offsets else 0
        if offset is None:
            return
        count = 0
        with open(self.path, "rb") as fh:
            fh.seek(offset)
            while fh.tell() <= stop_at:
                line = fh.readline()
                if not line:
                    break
                rec = JournalRecord.parse(line)
                if (run_id is None or rec.run == run_id) and (types is None or rec.type in types):
                    yield rec
                    count += 1
                    if limit is not None and count >= limit:
                        return

    def resume_plan(self, run_id: str) -> ResumePlan:
        """What a resume engine needs: last checkpoint, work done since it, and work left in flight."""
        run = self.run(run_id)
        cp = run.checkpoint
        cp_seq = cp.seq if cp else 0
        since = [s for s in (run.steps[i] for i in run.order) if s.status == "completed" and (s.finished_seq or 0) > cp_seq]
        flight = [s for s in (run.steps[i] for i in run.order) if s.status == "started"]
        failed = [s for s in (run.steps[i] for i in run.order) if s.status == "failed"]
        # checkpoint_seq is the resume cursor: the first seq AFTER the
        # checkpoint record (records to replay start there).
        return ResumePlan(run_id=run_id, needs_resume=not run.finished, status=run.status,
                          checkpoint_seq=(cp.seq + 1) if cp else None, checkpoint_label=cp.data.get("label") if cp else None,
                          checkpoint_state=cp.data.get("state") if cp else None, completed_since_checkpoint=since,
                          in_flight=flight, failed=failed, last_seq=run.last_seq, resumes=run.resumes)

    # ------------------------------------------------------------------ verification
    def verify(self) -> VerifyReport:
        """Re-read the whole file and check every hash, link and sequence number."""
        with self._lock:
            if self._fd is not None and self._unsynced:
                os.fsync(self._fd)
        try:
            records, _, good_end, torn = self._scan()
        except JournalCorruptionError as exc:
            return VerifyReport(False, 0, 0, GENESIS_HASH, error=str(exc), error_seq=exc.seq)
        last = records[-1] if records else None
        return VerifyReport(True, len(records), last.seq if last else 0, last.hash if last else GENESIS_HASH,
                            torn_tail_bytes=torn)

    # ------------------------------------------------------------------- compaction
    def compact(self) -> dict:
        """Atomically rewrite the log without finished runs and without pre-checkpoint history of active runs.

        Retained records keep their sequence numbers; hashes are regenerated. A leading ``COMPACTION``
        record (seq 0) carries the old head hash, so the cut is itself auditable.
        """
        with self._lock:
            self._require_writable()
            os.fsync(self._fd)
            old = list(self.records())
            old_head = self._head
            keep: list = []
            dropped_runs = sorted(r.run_id for r in self._runs.values() if r.finished)
            for rec in old:
                run = self._runs.get(rec.run)
                if run is None or run.finished:
                    continue
                cp = run.checkpoint
                if rec.type == RUN_STARTED or cp is None or rec.seq >= cp.seq:
                    keep.append(rec)
            marker = JournalRecord.build(0, "-", COMPACTION, {"dropped_records": len(old) - len(keep),
                                                              "dropped_runs": dropped_runs, "from_head": old_head,
                                                              "kept_records": len(keep), "last_seq": self._last_seq},
                                         GENESIS_HASH)
            rebuilt, prev = [marker], marker.hash
            for rec in keep:
                new = JournalRecord.build(rec.seq, rec.run, rec.type, rec.data, prev, ts=rec.ts)
                rebuilt.append(new)
                prev = new.hash
            fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".compact", dir=str(self.path.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    for rec in rebuilt:
                        fh.write(rec.to_line())
                    fh.flush()
                    os.fsync(fh.fileno())
                os.close(self._fd)
                self._fd = None
                os.replace(tmp, self.path)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                if self._fd is None:
                    self._fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0))
                raise
            self._runs, self._keys, self._seqs, self._offsets = {}, {}, [], []
            self._last_seq, self._head, self._unsynced = 0, GENESIS_HASH, 0
            self._load(verify=True)
            self._fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0))
            return {"dropped_records": len(old) - len(keep), "kept_records": len(keep), "dropped_runs": dropped_runs,
                    "from_head": old_head, "new_head": self._head}


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


# --------------------------------------------------------------------------- self-check / CLI
def main(argv: Optional[list] = None) -> int:
    """``python -m apex.runtime.journal`` self-check, or ``verify|summary PATH`` on an existing journal."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv:
        if len(argv) != 2 or argv[0] not in ("verify", "summary"):
            print("usage: python -m apex.runtime.journal [verify|summary PATH]", file=sys.stderr)
            return 2
        with ExecutionJournal(argv[1], read_only=True, verify_on_open=False) as j:
            report = j.verify()
            if argv[0] == "verify":
                print(json.dumps(dataclasses.asdict(report)))
                return 0 if report.ok else 1
            for r in j.runs():
                print(json.dumps({"run": r.run_id, "status": r.status, "steps": len(r.steps), "last_seq": r.last_seq,
                                  "resumes": r.resumes}))
            return 0
    with tempfile.TemporaryDirectory(prefix="apex096_") as tmp:
        path = Path(tmp) / "journal.jsonl"
        with ExecutionJournal(path) as j:
            j.begin_run("r1", "self-check")
            result, ran = j.run_step("r1", "s1", lambda: {"answer": 42}, idempotency_key="k1")
            j.checkpoint("r1", {"cursor": 1}, label="after-s1")
            j.step_started("r1", "s2")
        with ExecutionJournal(path) as j:  # "restart": the in-flight step must be visible, k1 must not re-run
            plan = j.resume_plan("r1")
            again, ran_again = j.run_step("r1", "s1b", lambda: {"answer": -1}, idempotency_key="k1")
            ok = (result == {"answer": 42} and ran and again == {"answer": 42} and not ran_again
                  and [s.step_id for s in plan.in_flight] == ["s2"] and plan.checkpoint_state == {"cursor": 1}
                  and j.verify().ok)
    if not ok:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
