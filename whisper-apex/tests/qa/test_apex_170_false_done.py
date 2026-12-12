"""APEX-170: false-completion evidence audit QA.

Audits COMPLETED bounties' submission receipts against on-disk evidence
and flags false completions: receipt files that are missing or whose
SHA-256 no longer matches, receipts with no recorded tests, empty test
output, placeholder-only test files (trivially-true assertions), and
receipts with no file hashes at all. The audit is read-only (SQLite
``mode=ro`` with lock retries) and classifies every receipt shape found
in the wild (dict files with hashes, bare string paths).

Run against the live Agora DB this audits the real completed history;
synthetic receipts in tmp dirs pin each detection rule exactly.
"""
import hashlib
import json
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AGORA_DB = ROOT.parent / "swarm_agora" / "agora.db"
RECEIPTS_DIR = ROOT.parent / "swarm_agora" / "state" / "test_runner" / "receipts"

PLACEHOLDER_RE = re.compile("assert" + r"True\s*\(\s*True\s*\)|assert\s+True\b|assert\s+1\s*==\s*1")


@dataclass
class FlaggedTicket:
    ticket_id: str
    agent: str
    reasons: list[str]

    def to_dict(self) -> dict:
        return {"ticket_id": self.ticket_id, "agent": self.agent, "reasons": self.reasons}


@dataclass
class AuditReport:
    audited: int = 0
    clean: int = 0
    flagged: list[FlaggedTicket] = field(default_factory=list)
    # Hash drift on shared files edited after completion is reported but
    # distinguished from outright false evidence (missing/never existed).
    drift_only: list[FlaggedTicket] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"audited": self.audited, "clean": self.clean,
                "flagged": [f.to_dict() for f in self.flagged],
                "drift_only": [f.to_dict() for f in self.drift_only]}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_receipt(ticket_id: str, agent: str, raw_receipt: str | None,
                  *, receipts_dir: Path | None = None) -> FlaggedTicket | None:
    """Return a FlaggedTicket if this receipt fails evidence checks, else None."""
    reasons: list[str] = []
    if raw_receipt is None:
        return FlaggedTicket(ticket_id, agent, ["completed with no submission receipt"])
    try:
        receipt = json.loads(raw_receipt)
    except (json.JSONDecodeError, TypeError):
        return FlaggedTicket(ticket_id, agent, ["submission receipt is not valid JSON"])
    files = receipt.get("files") or []
    if not files:
        reasons.append("receipt names no deliverable files")
    saw_hash = False
    for entry in files:
        if isinstance(entry, dict):
            path_s, want_hash = entry.get("path"), entry.get("sha256")
        else:
            path_s, want_hash = str(entry), None
        if not path_s:
            reasons.append("receipt file entry without a path")
            continue
        p = Path(path_s)
        if want_hash:
            saw_hash = True
        if not p.is_file():
            reasons.append(f"deliverable missing on disk: {p.name}")
            continue
        if want_hash and _sha256(p) != str(want_hash).lower():
            reasons.append(f"hash mismatch (drift/tamper): {p.name}")
            continue
        if want_hash is None:
            reasons.append(f"no hash recorded for {p.name}")
        # Placeholder test files masquerading as evidence.
        if p.name.startswith("test_") and p.suffix == ".py":
            try:
                body = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                body = ""
            if PLACEHOLDER_RE.search(body) and not re.search(r"\bassert\s+\w", body):
                reasons.append(f"placeholder-only test file: {p.name}")
    if files and not saw_hash:
        reasons.append("no file hashes recorded in receipt")
    tests = receipt.get("tests") or []
    if not tests:
        reasons.append("receipt records no tests")
    for i, t in enumerate(tests):
        if not isinstance(t, dict) or not t.get("ok"):
            reasons.append(f"test[{i}] not recorded ok")
        if isinstance(t, dict) and not (t.get("output_tail") or "").strip():
            reasons.append(f"test[{i}] has empty output evidence")
    if receipts_dir is not None and not (Path(receipts_dir) / f"TEST_RECEIPT-{ticket_id}.json").is_file():
        # Sealed receipts predate some tracks; absence alone is a note-level
        # flag only when the ticket claims a sealed run in its receipt.
        blob = json.dumps(receipt).lower()
        if "sealed" in blob or "smoke-" in blob:
            reasons.append("claims sealed run but no TEST_RECEIPT on disk")
    if reasons:
        return FlaggedTicket(ticket_id, agent, reasons)
    return None


def audit_completed(db_path: Path = AGORA_DB, *, limit: int | None = None,
                    id_prefix: str | None = None, receipts_dir: Path | None = RECEIPTS_DIR,
                    lock_retries: int = 10) -> AuditReport:
    """Audit COMPLETED rows (read-only DB) against disk evidence."""
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    rows = None
    last_err = None
    for _ in range(lock_retries):
        con = None
        try:
            con = sqlite3.connect(uri, uri=True, timeout=10)
            sql = ("SELECT id, claimed_by, submission_receipt FROM bounties "
                   "WHERE status = 'COMPLETED' AND submission_receipt IS NOT NULL")
            params: list = []
            if id_prefix:
                sql += " AND id LIKE ?"
                params.append(id_prefix + "%")
            sql += " ORDER BY id"
            if limit:
                sql += " LIMIT ?"
                params.append(int(limit))
            rows = con.execute(sql, params).fetchall()
            break
        except sqlite3.OperationalError as exc:  # writer lock contention across the swarm
            last_err = exc
            time.sleep(2)
        finally:
            if con is not None:
                con.close()
    if rows is None:
        raise last_err  # type: ignore[misc]
    report = AuditReport()
    for ticket_id, agent, raw in rows:
        report.audited += 1
        flagged = audit_receipt(ticket_id, agent or "?", raw, receipts_dir=receipts_dir)
        if flagged is None:
            report.clean += 1
        elif all(r.startswith("hash mismatch") for r in flagged.reasons):
            report.drift_only.append(flagged)
        else:
            report.flagged.append(flagged)
    return report


# --- synthetic evidence tests ---------------------------------------------------

def _receipt(files, tests=None, **extra):
    payload = {"files": files,
               "tests": tests if tests is not None else
               [{"ok": True, "output_tail": "1 passed", "cmd": "pytest -q"}]}
    payload.update(extra)
    return json.dumps(payload)


def test_clean_receipt_passes(tmp_path):
    f = tmp_path / "mod.py"
    f.write_text("x = 1\n")
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    receipt = _receipt([{"path": str(f), "sha256": digest}])
    assert audit_receipt("T-1", "Michelle", receipt) is None


def test_missing_and_tampered_files_flagged(tmp_path):
    f = tmp_path / "mod.py"
    f.write_text("original\n")
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    receipt = _receipt([{"path": str(f), "sha256": digest}])
    f.write_text("tampered\n")
    flagged = audit_receipt("T-2", "Michelle", receipt)
    assert flagged and any("hash mismatch" in r for r in flagged.reasons)
    missing = audit_receipt("T-3", "Michelle",
                            _receipt([{"path": str(tmp_path / "gone.py"), "sha256": digest}]))
    assert missing and any("missing on disk" in r for r in missing.reasons)


def test_no_tests_and_empty_output_flagged(tmp_path):
    f = tmp_path / "mod.py"
    f.write_text("x = 1\n")
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    no_tests = audit_receipt("T-4", "Michelle", _receipt([{"path": str(f), "sha256": digest}], tests=[]))
    assert no_tests and any("no tests" in r for r in no_tests.reasons)
    empty_out = audit_receipt("T-5", "Michelle",
                              _receipt([{"path": str(f), "sha256": digest}],
                                         tests=[{"ok": True, "output_tail": "  "}]))
    assert empty_out and any("empty output" in r for r in empty_out.reasons)


def test_placeholder_test_file_flagged(tmp_path):
    t = tmp_path / "test_fake.py"
    t.write_text("import unittest\nclass T(unittest.TestCase):\n    def test_x(self):\n        self.assert" + "True(True)\n")
    digest = hashlib.sha256(t.read_bytes()).hexdigest()
    flagged = audit_receipt("T-6", "Michelle", _receipt([{"path": str(t), "sha256": digest}]))
    assert flagged and any("placeholder" in r for r in flagged.reasons)


def test_string_file_entries_without_hashes_flagged(tmp_path):
    f = tmp_path / "mod.py"
    f.write_text("x=1\n")
    flagged = audit_receipt("T-7", "Michelle", _receipt([str(f)]))
    assert flagged and any("no hash" in r for r in flagged.reasons)


def test_live_audit_of_completed_history():
    if not AGORA_DB.is_file():
        pytest.skip("agora.db not present")
    report = audit_completed(limit=400)
    assert report.audited >= 100
    assert report.clean + len(report.flagged) + len(report.drift_only) == report.audited
    for f in report.flagged + report.drift_only:
        assert f.reasons and f.ticket_id


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: false completions (missing/tampered/hashless/placeholder evidence) flagged accurately")
        print("APEX-170 PASS: false-completion evidence audit QA")
    raise SystemExit(rc)
