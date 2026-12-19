"""Real append, tamper, anchored truncation and process-concurrency acceptance."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from whisper_lang.stdlib import audit_log
from whisper_lang.stdlib.audit_log import AuditError, AuditLog
from whisper_lang.stdlib.jsonl_lib import iter_records, write_records


def test_disk_chain_reopen_unicode_and_event_snapshots(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    event = {"action": "build", "details": {"count": 3, "label": "\u03bb"}}
    first = log.append(event)
    event["details"]["count"] = 99
    first.event["details"]["count"] = 55
    assert first.event["details"]["count"] == 3
    second = AuditLog(path).append({"action": "test", "passed": 8})
    report = log.verify(expected_count=2, expected_tip=second.hash)
    assert report.count == 2 and second.previous_hash == first.hash
    rows = list(iter_records(path))
    assert [row["sequence"] for row in rows] == [1, 2]
    for row in rows:
        body = {key: value for key, value in row.items() if key != "hash"}
        expected = hashlib.sha256(json.dumps(
            body, sort_keys=True, ensure_ascii=False, allow_nan=False,
            separators=(",", ":")).encode("utf-8")).hexdigest()
        assert row["hash"] == expected
    assert rows[0]["event"] == {"action": "build", "details": {"count": 3, "label": "\u03bb"}}


@pytest.mark.parametrize("field,value,code", [
    ("event", {"amount": 900}, "HASH_MISMATCH"),
    ("previous_hash", "f" * 64, "CHAIN_MISMATCH"),
    ("sequence", 2, "SEQUENCE_MISMATCH"),
    ("hash", "f" * 64, "HASH_MISMATCH"),
])
def test_tampering_rejected_before_any_new_append(tmp_path, field, value, code):
    path = tmp_path / "tamper.jsonl"
    log = AuditLog(path)
    log.append({"amount": 5})
    log.append({"amount": 6})
    rows = list(iter_records(path))
    rows[0][field] = value
    write_records(path, rows)
    before = path.read_bytes()
    with pytest.raises(AuditError) as caught:
        log.append({"amount": 7})
    assert caught.value.code == code and caught.value.line_number == 1
    assert path.read_bytes() == before


def test_tail_deletion_requires_independent_anchor_and_reordering_fails(tmp_path):
    path = tmp_path / "truncated.jsonl"
    log = AuditLog(path)
    for number in range(3):
        log.append({"number": number})
    trusted = log.verify()
    rows = list(iter_records(path))
    write_records(path, rows[:-1])
    assert log.verify().count == 2
    with pytest.raises(AuditError, match="trusted anchor"):
        log.verify(expected_count=trusted.count, expected_tip=trusted.tip)
    write_records(path, [rows[1], rows[0], rows[2]])
    with pytest.raises(AuditError) as caught:
        log.verify()
    assert caught.value.code == "SEQUENCE_MISMATCH"
    write_records(path, [rows[0], rows[2]])
    with pytest.raises(AuditError) as caught:
        log.verify()
    assert caught.value.line_number == 2


def test_complete_rehash_still_fails_the_trusted_tip(tmp_path):
    original = AuditLog(tmp_path / "original.jsonl")
    original.append({"amount": 5})
    anchor = original.verify()
    rewritten = AuditLog(tmp_path / "rewritten.jsonl")
    rewritten.append({"amount": 900})
    assert rewritten.verify().count == anchor.count
    with pytest.raises(AuditError) as caught:
        rewritten.verify(expected_tip=anchor.tip)
    assert caught.value.code == "ANCHOR_MISMATCH"


def test_partial_record_blank_line_and_nonfinite_are_not_repaired(tmp_path):
    path = tmp_path / "partial.jsonl"
    log = AuditLog(path)
    log.append({"operation": "start"})
    good = path.read_bytes()
    for suffix in (b'{"partial":', b"\n", b'{"value":NaN}\n'):
        path.write_bytes(good + suffix)
        before = path.read_bytes()
        with pytest.raises(AuditError) as caught:
            log.append({"operation": "end"})
        assert caught.value.code == "CORRUPT_LOG" and caught.value.line_number == 2
        assert path.read_bytes() == before


def test_invalid_inputs_and_line_bounds_leave_valid_log_unchanged(tmp_path):
    path = tmp_path / "bounded.jsonl"
    log = AuditLog(path, max_line_bytes=400)
    record = log.append({"value": 1})
    before = path.read_bytes()
    cyclic = {}
    cyclic["self"] = cyclic
    for event in ([1], {"value": float("inf")}, {"value": object()}, cyclic, {1: "key"}):
        with pytest.raises(AuditError) as caught:
            log.append(event)
        assert caught.value.code == "INVALID_EVENT"
    with pytest.raises(AuditError) as caught:
        log.append({"large": "x" * 500})
    assert caught.value.code == "ENTRY_TOO_LARGE"
    assert path.read_bytes() == before
    assert log.verify(expected_tip=record.hash).count == 1
    for kwargs in ({"expected_count": True}, {"expected_count": -1}, {"expected_tip": "broken"}):
        with pytest.raises(AuditError):
            log.verify(**kwargs)
    with pytest.raises(AuditError) as caught:
        AuditLog(path, max_line_bytes=20).verify()
    assert caught.value.code == "CORRUPT_LOG"


def test_real_processes_serialize_verify_and_append(tmp_path):
    path = tmp_path / "processes.jsonl"
    code = '''
import sys
from whisper_lang.stdlib.audit_log import AuditLog
log = AuditLog(sys.argv[1])
for number in range(6):
    log.append({"worker": int(sys.argv[2]), "number": number})
print("APPEND_WORKER_OK")
'''
    root = Path(__file__).resolve().parents[2]
    workers = [subprocess.Popen([sys.executable, "-c", code, str(path), str(worker)],
                               cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True) for worker in range(3)]
    try:
        for worker in workers:
            stdout, stderr = worker.communicate(timeout=25)
            assert worker.returncode == 0, stderr
            assert "APPEND_WORKER_OK" in stdout
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.communicate()
    report = AuditLog(path).verify(expected_count=18)
    rows = list(iter_records(path))
    assert [row["sequence"] for row in rows] == list(range(1, 19))
    assert {(row["event"]["worker"], row["event"]["number"]) for row in rows} == {
        (worker, number) for worker in range(3) for number in range(6)}
    assert report.tip == rows[-1]["hash"]


def test_real_whisper_vm_invokes_public_log_api(tmp_path):
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    source = '''
fn main(audit, path):
    let log = audit.AuditLog(path)
    log.append({"action": "vm", "value": 7})
    return log.verify().count
'''
    path = tmp_path / "vm.jsonl"
    interpreter = WhisperInterpreter(parse_program(source))
    assert interpreter.call("main", [audit_log, str(path)]) == 1
    assert list(iter_records(path))[0]["event"] == {"action": "vm", "value": 7}
    second = audit_log.append(path, {"action": "module"})
    assert audit_log.verify(path, expected_tip=second.hash).count == 2


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_463_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
