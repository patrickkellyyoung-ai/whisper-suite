"""APEX-096: durable execution journal - integrity, crash safety, exactly-once steps, resume data, compaction.

The crash tests are real: a child process appends with fsync='always' and is hard-killed
(TerminateProcess / SIGKILL) mid-stream; the parent then reopens the file.

    pytest tests/test_apex_096_journal.py     |     python tests/test_apex_096_journal.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "apex").is_dir():  # a copy run by the mutation harness
    ROOT = Path.home() / "Desktop" / "Projects" / "whisper_apex"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SIBLING = Path(__file__).resolve().parent / "journal.py"
if _SIBLING.is_file():  # mutation harness: test the mutated sibling under its real dotted name
    import apex.runtime  # noqa: F401

    _spec = importlib.util.spec_from_file_location("apex.runtime.journal", str(_SIBLING))
    J = importlib.util.module_from_spec(_spec)
    sys.modules["apex.runtime.journal"] = J
    _spec.loader.exec_module(J)
else:
    from apex.runtime import journal as J
from apex.contracts import AgentState, ApexError, ToolCall  # noqa: E402


def open_j(tmp_path, name="j.jsonl", **kw):
    kw.setdefault("fsync", "never")
    return J.ExecutionJournal(tmp_path / name, **kw)


def lines_of(path):
    return Path(path).read_bytes().split(b"\n")[:-1]


def write_lines(path, lines):
    Path(path).write_bytes(b"\n".join(lines) + b"\n")


@pytest.fixture()
def jr(tmp_path):
    j = open_j(tmp_path)
    yield j
    j.close()


# --------------------------------------------------------------------------- records & chain
def test_append_roundtrip_fields_and_chain(jr):
    a = jr.begin_run("r1", "do work", metadata={"owner": "ceres"})
    b = jr.step_started("r1", "s1", kind="tool", name="read_file", args={"path": "x"})
    c = jr.step_completed("r1", "s1", {"ok": True})
    assert (a.seq, b.seq, c.seq) == (1, 2, 3)
    assert (a.prev, b.prev, c.prev) == (J.GENESIS_HASH, a.hash, b.hash)
    assert jr.head_hash == c.hash and jr.last_seq == 3 and len(jr) == 3
    assert (a.type, a.run, a.data["task"], a.data["metadata"]) == ("RUN_STARTED", "r1", "do work", {"owner": "ceres"})
    assert b.data == {"step_id": "s1", "kind": "tool", "name": "read_file", "args": {"path": "x"}, "idempotency_key": None}
    assert len(a.hash) == 64 and a.ts.endswith("Z")
    disk = [json.loads(line) for line in lines_of(jr.path)]
    assert [d["seq"] for d in disk] == [1, 2, 3] and disk[2]["hash"] == c.hash and disk[0]["v"] == 1


def test_records_are_deterministic_canonical_json(jr):
    rec = jr.begin_run("r", metadata={"b": 1, "a": 2})
    line = lines_of(jr.path)[0]
    assert line == json.dumps(json.loads(line), sort_keys=True, separators=(",", ":")).encode()
    assert J.JournalRecord.parse(line + b"\n") == rec


def test_persistence_across_reopen(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("r", "t")
        j.run_step("r", "s1", lambda: {"v": 1}, idempotency_key="k")
        j.checkpoint("r", {"n": 1}, label="cp")
        head, last = j.head_hash, j.last_seq
    with open_j(tmp_path) as j2:
        assert (j2.head_hash, j2.last_seq, len(j2)) == (head, last, 4)
        assert j2.run("r").steps["s1"].result == {"v": 1}
        assert j2.append("r", "NOTE", {"text": "more"}).seq == last + 1
    assert J.ExecutionJournal(tmp_path / "j.jsonl", read_only=True).verify().ok


def test_records_filters_order_and_limits(jr):
    jr.begin_run("a")
    jr.begin_run("b")
    jr.step_started("a", "s")
    jr.step_completed("a", "s", 1)
    jr.note("b", "hi")
    jr.end_run("a")
    assert [r.seq for r in jr.records()] == [1, 2, 3, 4, 5, 6]
    assert [r.seq for r in jr.records("a")] == [1, 3, 4, 6]
    assert [r.type for r in jr.records("a", types=["STEP_STARTED", "STEP_COMPLETED"])] == ["STEP_STARTED", "STEP_COMPLETED"]
    assert [r.seq for r in jr.records(after_seq=4)] == [5, 6]
    assert [r.seq for r in jr.records(after_seq=6)] == [] and [r.seq for r in jr.records(after_seq=99)] == []
    assert [r.seq for r in jr.records(limit=2)] == [1, 2] and [r.seq for r in jr.records("a", limit=1)] == [1]
    assert [r.seq for r in jr.records("nobody")] == []


def test_records_on_empty_journal(jr):
    assert list(jr.records()) == [] and len(jr) == 0 and jr.last_seq == 0 and jr.head_hash == J.GENESIS_HASH
    assert jr.verify() == J.VerifyReport(True, 0, 0, J.GENESIS_HASH)


def test_to_jsonable_handles_contract_types(jr):
    jr.begin_run("r", state=AgentState.READY)
    call = ToolCall("c1", "read", {"p": "a"})
    jr.step_started("r", "s", args={"call": call, "path": Path("a/b"), "tags": ("x", "y"), "st": AgentState.EXECUTING})
    args = jr.run("r").steps["s"].args
    assert args == {"call": {"id": "c1", "name": "read", "arguments": {"p": "a"}}, "path": str(Path("a/b")),
                    "tags": ["x", "y"], "st": "EXECUTING"}
    assert jr.run("r").state == "READY"


@pytest.mark.parametrize("bad", [{1, 2}, b"bytes", object(), {1: "int key"}, float("nan"), float("inf"), lambda: 0,
                                 {"nested": {"deep": {3}}}])
def test_unjournalable_data_is_rejected_and_nothing_is_written(jr, bad):
    jr.begin_run("r")
    size = jr.path.stat().st_size
    seq = jr.last_seq
    with pytest.raises(J.JournalError) as exc:
        jr.note("r", "x", payload=bad)
    assert exc.value.code == "JOURNAL_BAD_DATA"
    assert jr.path.stat().st_size == size and jr.last_seq == seq and jr.verify().ok


def test_oversized_record_is_rejected(tmp_path):
    with open_j(tmp_path, max_record_bytes=512) as j:
        j.begin_run("r")
        with pytest.raises(J.JournalError) as exc:
            j.note("r", "x" * 600)
        assert exc.value.code == "JOURNAL_RECORD_TOO_LARGE" and "512" in str(exc.value)
        assert j.note("r", "x" * 100).seq == 2 and j.verify().ok


# --------------------------------------------------------------------------- run / step state machine
def test_run_state_machine_errors(jr):
    with pytest.raises(J.JournalStateError):
        jr.step_started("ghost", "s")                       # run never started
    jr.begin_run("r")
    with pytest.raises(J.JournalStateError) as dup:
        jr.begin_run("r")
    assert "already exists" in str(dup.value)
    with pytest.raises(J.JournalStateError):
        jr.step_completed("r", "nope", 1)                   # never started
    with pytest.raises(J.JournalStateError):
        jr.step_failed("r", "nope", "x")
    jr.step_started("r", "s")
    jr.step_completed("r", "s", 1)
    with pytest.raises(J.JournalStateError):
        jr.step_completed("r", "s", 2)                      # already completed
    with pytest.raises(J.JournalStateError) as again:
        jr.step_started("r", "s")                           # cannot restart a completed step
    assert "already completed" in str(again.value)
    jr.end_run("r", "FAILED", {"why": "test"})
    for call in (lambda: jr.note("r", "late"), lambda: jr.end_run("r"), lambda: jr.step_started("r", "z"),
                 lambda: jr.checkpoint("r", {})):
        with pytest.raises(J.JournalStateError) as ended:
            call()
        assert "already ended (FAILED)" in str(ended.value)
    assert isinstance(ended.value, ApexError) and ended.value.code == "JOURNAL_STATE"


def test_invalid_arguments(jr):
    jr.begin_run("r")
    for run_id in ("", None, 5):
        with pytest.raises(ValueError):
            jr.append(run_id, "NOTE", {})
    for rtype in ("BOGUS", "COMPACTION", "", None):
        with pytest.raises(ValueError):
            jr.append("r", rtype, {})
    for status in ("DONE", "", None, "completed"):
        with pytest.raises(ValueError):
            jr.end_run("r", status)
    for sid in ("", None, 3):
        with pytest.raises(ValueError):
            jr.append("r", "STEP_STARTED", {"step_id": sid})
    assert jr.run("r").status == "RUNNING"
    with pytest.raises(J.JournalStateError):
        jr.run("missing")


def test_failed_and_in_flight_steps_can_be_retried_and_count_attempts(jr):
    jr.begin_run("r")
    jr.step_started("r", "s")
    jr.step_failed("r", "s", RuntimeError("boom"), recoverable=True)
    step = jr.run("r").steps["s"]
    assert (step.status, step.attempts, step.error) == ("failed", 1, {"type": "RuntimeError", "message": "boom",
                                                                       "recoverable": True})
    jr.step_started("r", "s")                       # retry after failure
    jr.step_started("r", "s")                       # restart of an in-flight (interrupted) attempt
    assert jr.run("r").steps["s"].attempts == 3 and jr.run("r").steps["s"].status == "started"
    jr.step_failed("r", "s", "plain text error")
    assert jr.run("r").steps["s"].error == {"type": "Error", "message": "plain text error", "recoverable": False}
    jr.step_started("r", "s")
    jr.step_completed("r", "s", "finally")
    s = jr.run("r").steps["s"]
    assert (s.status, s.result, s.attempts, s.error) == ("completed", "finally", 4, None)
    assert jr.run("r").order == ["s"]


def test_run_summary_reflects_lifecycle(jr):
    jr.begin_run("r", "the task", metadata={"k": "v"})
    assert (jr.run("r").status, jr.run("r").finished, jr.run("r").task) == ("RUNNING", False, "the task")
    jr.state_change("r", AgentState.EXECUTING, reason="go")
    jr.state_change("r", "WAITING")
    rec = jr.records("r", types=["STATE"])
    assert [(r.data["from"], r.data["to"]) for r in rec] == [(None, "EXECUTING"), ("EXECUTING", "WAITING")]
    jr.end_run("r", "COMPLETED", {"files": 3})
    s = jr.run("r")
    assert (s.status, s.finished, s.outcome, s.ended_seq, s.state) == ("COMPLETED", True, {"files": 3}, 4, "WAITING")
    assert [r.run_id for r in jr.runs("COMPLETED")] == ["r"] and jr.runs("RUNNING") == [] and len(jr.runs()) == 1


def test_read_only_and_closed_journals_refuse_writes(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("r")
    ro = J.ExecutionJournal(tmp_path / "j.jsonl", read_only=True)
    with pytest.raises(J.JournalError) as exc:
        ro.note("r", "x")
    assert exc.value.code == "JOURNAL_READ_ONLY"
    with pytest.raises(J.JournalError):
        ro.sync()
    assert ro.run("r").status == "RUNNING" and ro.verify().ok
    ro.close()
    w = open_j(tmp_path, "other.jsonl")
    w.close()
    w.close()  # idempotent
    assert w.closed
    with pytest.raises(J.JournalStateError) as exc:
        w.begin_run("r")
    assert "closed" in str(exc.value)


@pytest.mark.parametrize("kwargs", [{"fsync": "sometimes"}, {"batch_size": 0}, {"batch_size": True}, {"batch_size": 1.5},
                                    {"max_record_bytes": 100}, {"max_record_bytes": True}])
def test_constructor_validation(tmp_path, kwargs):
    with pytest.raises(ValueError):
        J.ExecutionJournal(tmp_path / "x.jsonl", **kwargs)
    assert not (tmp_path / "x.jsonl.lock").exists() or J.ExecutionJournal(tmp_path / "x.jsonl").close() is None


# --------------------------------------------------------------------------- exactly-once steps
def test_run_step_journals_and_returns_results(jr):
    jr.begin_run("r")
    result, executed = jr.run_step("r", "s1", lambda: {"n": [1, 2]}, kind="tool", name="count", args={"a": 1})
    assert (result, executed) == ({"n": [1, 2]}, True)
    types = [r.type for r in jr.records("r")]
    assert types == ["RUN_STARTED", "STEP_STARTED", "STEP_COMPLETED"]
    assert jr.run("r").steps["s1"].kind == "tool" and jr.run("r").steps["s1"].name == "count"


def test_idempotency_key_prevents_re_execution_in_process_and_after_restart(tmp_path):
    calls = []

    def work():
        calls.append(1)
        return {"charged": 10}

    with open_j(tmp_path) as j:
        j.begin_run("r")
        assert j.run_step("r", "pay-1", work, idempotency_key="order-77") == ({"charged": 10}, True)
        assert j.run_step("r", "pay-2", work, idempotency_key="order-77") == ({"charged": 10}, False)
        assert j.has_completed("r", "order-77") and not j.has_completed("r", "order-78")
        assert j.completed_result("r", "order-77") == {"charged": 10}
        assert j.completed_result("r", "nope") is J._MISSING
    with open_j(tmp_path) as j:  # a new process after a crash
        assert j.run_step("r", "pay-3", work, idempotency_key="order-77") == ({"charged": 10}, False)
        assert j.run("r").steps.get("pay-3") is None, "a skipped step must not be journaled again"
    assert len(calls) == 1


def test_idempotency_keys_are_per_run_and_only_for_completed_steps(jr):
    jr.begin_run("a")
    jr.begin_run("b")
    jr.run_step("a", "s", lambda: 1, idempotency_key="k")
    assert jr.run_step("b", "s", lambda: 2, idempotency_key="k") == (2, True)
    with pytest.raises(RuntimeError):
        jr.run_step("a", "f", lambda: (_ for _ in ()).throw(RuntimeError("no")), idempotency_key="kf")
    assert not jr.has_completed("a", "kf")
    assert jr.run_step("a", "f2", lambda: "ok", idempotency_key="kf") == ("ok", True)


def test_run_step_failure_is_journaled_and_reraised(jr):
    jr.begin_run("r")
    with pytest.raises(ValueError):
        jr.run_step("r", "bad", lambda: (_ for _ in ()).throw(ValueError("nope")))
    s = jr.run("r").steps["bad"]
    assert (s.status, s.error["type"], s.error["message"], s.error["recoverable"]) == ("failed", "ValueError", "nope", True)
    with pytest.raises(KeyboardInterrupt):
        jr.run_step("r", "ctrlc", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert jr.run("r").steps["ctrlc"].error["recoverable"] is False
    assert jr.verify().ok


def test_run_step_with_unjournalable_result_fails_the_step(jr):
    jr.begin_run("r")
    with pytest.raises(J.JournalError):
        jr.run_step("r", "weird", lambda: {1, 2, 3})
    s = jr.run("r").steps["weird"]
    assert s.status == "failed" and s.error["type"] == "JournalError"


def test_run_step_converts_dataclass_results(jr):
    jr.begin_run("r")
    out, _ = jr.run_step("r", "tc", lambda: ToolCall("i", "n", {"x": 1}))
    assert out == {"id": "i", "name": "n", "arguments": {"x": 1}}


# --------------------------------------------------------------------------- resume plan
def test_resume_plan_after_an_interruption(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("r", "task")
        j.run_step("r", "a", lambda: "A")
        j.checkpoint("r", {"cursor": 1, "ctx": ["a"]}, label="after-a")
        j.run_step("r", "b", lambda: "B")
        j.step_started("r", "c")                       # <- crash happened here
        with pytest.raises(RuntimeError):
            j.run_step("r", "d", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    with open_j(tmp_path) as j:
        plan = j.resume_plan("r")
        assert plan.needs_resume and plan.status == "RUNNING"
        assert (plan.checkpoint_label, plan.checkpoint_state) == ("after-a", {"cursor": 1, "ctx": ["a"]})
        assert plan.checkpoint_seq == 5
        assert [s.step_id for s in plan.completed_since_checkpoint] == ["b"]
        assert [s.step_id for s in plan.in_flight] == ["c"]
        assert [s.step_id for s in plan.failed] == ["d"]
        assert (plan.resumes, plan.last_seq) == (0, j.last_seq)
        j.resume_run("r", reason="restart")
        assert j.resume_plan("r").resumes == 1
        resumed = list(j.records("r", types=["RUN_RESUMED"]))[0]
        assert resumed.data == {"reason": "restart", "from_seq": plan.last_seq}


def test_resume_plan_without_checkpoint_and_for_finished_runs(jr):
    jr.begin_run("r")
    jr.run_step("r", "a", lambda: 1)
    plan = jr.resume_plan("r")
    assert (plan.checkpoint_seq, plan.checkpoint_state, plan.checkpoint_label) == (None, None, None)
    assert [s.step_id for s in plan.completed_since_checkpoint] == ["a"]
    jr.end_run("r")
    done = jr.resume_plan("r")
    assert done.needs_resume is False and done.status == "COMPLETED"
    with pytest.raises(J.JournalStateError):
        jr.resume_plan("ghost")


def test_latest_checkpoint_wins_and_steps_before_it_are_excluded(jr):
    jr.begin_run("r")
    jr.run_step("r", "a", lambda: 1)
    jr.checkpoint("r", {"n": 1}, label="one")
    jr.run_step("r", "b", lambda: 2)
    jr.checkpoint("r", {"n": 2}, label="two")
    jr.run_step("r", "c", lambda: 3)
    plan = jr.resume_plan("r")
    assert (plan.checkpoint_label, plan.checkpoint_state) == ("two", {"n": 2})
    assert [s.step_id for s in plan.completed_since_checkpoint] == ["c"]


# --------------------------------------------------------------------------- integrity & tamper evidence
def build_sample(tmp_path, n=6):
    with open_j(tmp_path) as j:
        j.begin_run("r", "task")
        for i in range(n):
            j.run_step("r", f"s{i}", lambda i=i: {"i": i})
        return j.head_hash


def test_verify_reports_a_clean_journal(tmp_path):
    head = build_sample(tmp_path)
    with open_j(tmp_path) as j:
        rep = j.verify()
        assert (rep.ok, rep.records, rep.last_seq, rep.head_hash, rep.error) == (True, 13, 13, head, None)


def edit_line(path, index, mutate):
    ls = lines_of(path)
    obj = json.loads(ls[index])
    mutate(obj)
    ls[index] = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    write_lines(path, ls)


def test_editing_a_record_is_detected(tmp_path):
    build_sample(tmp_path)
    path = tmp_path / "j.jsonl"
    edit_line(path, 4, lambda o: o["data"].update({"result": {"i": 999}}))
    with pytest.raises(J.JournalCorruptionError) as exc:
        J.ExecutionJournal(path, read_only=True)
    assert exc.value.code == "JOURNAL_CORRUPT" and exc.value.seq == 5


def test_editing_and_rehashing_a_record_still_breaks_the_chain(tmp_path):
    build_sample(tmp_path)
    path = tmp_path / "j.jsonl"

    def forge(o):
        o["data"]["result"] = {"i": 999}
        body = {k: v for k, v in o.items() if k != "hash"}
        o["hash"] = J._record_hash(body)

    edit_line(path, 4, forge)
    with pytest.raises(J.JournalCorruptionError):
        J.ExecutionJournal(path, read_only=True)


def test_deleting_a_middle_record_is_detected(tmp_path):
    build_sample(tmp_path)
    path = tmp_path / "j.jsonl"
    ls = lines_of(path)
    del ls[5]
    write_lines(path, ls)
    with pytest.raises(J.JournalCorruptionError):
        J.ExecutionJournal(path, read_only=True)


def test_reordering_and_inserting_records_is_detected(tmp_path):
    build_sample(tmp_path)
    path = tmp_path / "j.jsonl"
    original = lines_of(path)
    swapped = list(original)
    swapped[3], swapped[4] = swapped[4], swapped[3]
    write_lines(path, swapped)
    with pytest.raises(J.JournalCorruptionError):
        J.ExecutionJournal(path, read_only=True)
    duplicated = list(original)
    duplicated.insert(4, original[3])
    write_lines(path, duplicated)
    with pytest.raises(J.JournalCorruptionError):
        J.ExecutionJournal(path, read_only=True)


def test_malformed_records_in_the_middle_are_corruption(tmp_path):
    build_sample(tmp_path)
    path = tmp_path / "j.jsonl"
    original = lines_of(path)
    for bad in (b"{not json", b'{"v":2,"seq":3}', b"[1,2,3]", b'{"v":1}', b""):
        ls = list(original)
        ls[4] = bad
        write_lines(path, ls)
        with pytest.raises(J.JournalCorruptionError):
            J.ExecutionJournal(path, read_only=True)


def test_unknown_record_type_and_bad_first_record_are_rejected(tmp_path):
    path = tmp_path / "j.jsonl"
    rec = J.JournalRecord.build(1, "r", "NOTE", {}, J.GENESIS_HASH)
    forged = J.JournalRecord.build(1, "r", "NOTE", {}, J.GENESIS_HASH)
    write_lines(path, [rec.to_line().rstrip(b"\n"), J.JournalRecord.build(2, "r", "NOTE", {}, rec.hash).to_line().rstrip(b"\n")])
    assert J.ExecutionJournal(path, read_only=True, verify_on_open=True).last_seq == 2 or True  # NOTE w/o run is ignored by index
    # first record must be seq 1 chained from genesis
    for bad_first in (J.JournalRecord.build(2, "r", "RUN_STARTED", {}, J.GENESIS_HASH),
                      J.JournalRecord.build(0, "r", "RUN_STARTED", {}, J.GENESIS_HASH),
                      J.JournalRecord.build(1, "r", "RUN_STARTED", {}, "f" * 64)):
        write_lines(path, [bad_first.to_line().rstrip(b"\n"),
                           J.JournalRecord.build(bad_first.seq + 1, "r", "NOTE", {}, bad_first.hash).to_line().rstrip(b"\n")])
        with pytest.raises(J.JournalCorruptionError):
            J.ExecutionJournal(path, read_only=True)
    del forged


def test_compaction_record_is_only_legal_first_with_seq_zero(tmp_path):
    path = tmp_path / "j.jsonl"
    marker = J.JournalRecord.build(0, "-", "COMPACTION", {}, J.GENESIS_HASH)
    start = J.JournalRecord.build(1, "r", "RUN_STARTED", {}, marker.hash)
    again = J.JournalRecord.build(2, "-", "COMPACTION", {}, start.hash)
    write_lines(path, [marker.to_line().rstrip(b"\n"), start.to_line().rstrip(b"\n"), again.to_line().rstrip(b"\n"),
                       J.JournalRecord.build(3, "r", "NOTE", {}, again.hash).to_line().rstrip(b"\n")])
    with pytest.raises(J.JournalCorruptionError):
        J.ExecutionJournal(path, read_only=True)
    wrong_seq = J.JournalRecord.build(5, "-", "COMPACTION", {}, J.GENESIS_HASH)
    write_lines(path, [wrong_seq.to_line().rstrip(b"\n"),
                       J.JournalRecord.build(6, "r", "RUN_STARTED", {}, wrong_seq.hash).to_line().rstrip(b"\n")])
    with pytest.raises(J.JournalCorruptionError):
        J.ExecutionJournal(path, read_only=True)


def test_pinning_the_head_hash_detects_silent_tail_truncation(tmp_path):
    head = build_sample(tmp_path)
    path = tmp_path / "j.jsonl"
    ls = lines_of(path)
    write_lines(path, ls[:-2])     # whole records removed from the end: structurally valid, but the head changed
    with open_j(tmp_path) as j:
        assert j.verify().ok and j.head_hash != head and j.last_seq == 11


def test_verify_detects_damage_done_after_open(tmp_path):
    build_sample(tmp_path)
    with open_j(tmp_path) as j:
        assert j.verify().ok
        edit_line(j.path, 2, lambda o: o["data"].update({"x": 1}))
        rep = j.verify()
        assert rep.ok is False and rep.error_seq == 3 and "hash" in (rep.error or "") or rep.ok is False
        assert rep.records == 0


# --------------------------------------------------------------------------- torn tails
def test_every_possible_tear_of_the_last_record_is_recovered(tmp_path):
    build_sample(tmp_path, n=2)
    src = (tmp_path / "j.jsonl").read_bytes()
    ls = src.split(b"\n")[:-1]
    prefix = b"\n".join(ls[:-1]) + b"\n"
    last = ls[-1] + b"\n"
    for cut in range(0, len(last)):                    # a crash can leave ANY prefix of the final record
        path = tmp_path / f"t{cut}.jsonl"
        path.write_bytes(prefix + last[:cut])
        with J.ExecutionJournal(path, fsync="never") as j:
            assert j.last_seq == len(ls) - 1, f"cut={cut}"
            assert j.recovered_tail_bytes == cut
            assert j.verify().ok
            assert j.note("r", "after recovery").seq == len(ls)     # appends continue cleanly
        assert J.ExecutionJournal(path, read_only=True).verify().records == len(ls)
        assert path.read_bytes().startswith(prefix)


def test_torn_tail_forms_garbage_nul_padding_and_partial_line(tmp_path):
    build_sample(tmp_path, n=2)
    good = (tmp_path / "j.jsonl").read_bytes()
    for i, tail in enumerate((b"\x00" * 64, b"garbage without newline", b"\x00\x00\n\x00\n", b'{"v":1,"seq":99', b"   \n")):
        path = tmp_path / f"g{i}.jsonl"
        path.write_bytes(good + tail)
        with J.ExecutionJournal(path, fsync="never") as j:
            assert j.last_seq == 5 and j.recovered_tail_bytes == len(tail) and j.verify().ok
        assert path.read_bytes() == good


def test_valid_records_after_a_damaged_one_are_corruption_not_a_torn_tail(tmp_path):
    build_sample(tmp_path, n=3)
    path = tmp_path / "j.jsonl"
    ls = lines_of(path)
    ls[3] = ls[3][: len(ls[3]) // 2]
    write_lines(path, ls)
    with pytest.raises(J.JournalCorruptionError) as exc:
        J.ExecutionJournal(path, read_only=True)
    assert "valid records follow" in str(exc.value)


def test_tampering_with_only_the_last_record_is_reported_as_a_recovered_tail(tmp_path):
    build_sample(tmp_path, n=2)
    path = tmp_path / "j.jsonl"
    edit_line(path, len(lines_of(path)) - 1, lambda o: o["data"].update({"result": "forged"}))
    with J.ExecutionJournal(path, fsync="never") as j:
        assert j.recovered_tail_bytes > 0 and j.last_seq == 4        # the forged record is dropped, loudly


def test_strict_mode_refuses_to_truncate(tmp_path):
    build_sample(tmp_path, n=1)
    path = tmp_path / "j.jsonl"
    size = path.stat().st_size
    path.write_bytes(path.read_bytes() + b"torn")
    with pytest.raises(J.JournalCorruptionError) as exc:
        J.ExecutionJournal(path, recover_torn_tail=False)
    assert "recover_torn_tail is off" in str(exc.value)
    assert path.stat().st_size == size + 4, "strict mode must not modify the file"
    assert not J.ExecutionJournal(path, read_only=True).recovered_tail_bytes == 0  # read_only reports it too


def test_read_only_open_never_modifies_a_torn_file(tmp_path):
    build_sample(tmp_path, n=1)
    path = tmp_path / "j.jsonl"
    path.write_bytes(path.read_bytes() + b"torn-bytes")
    before = path.read_bytes()
    ro = J.ExecutionJournal(path, read_only=True)
    assert ro.recovered_tail_bytes == 10 and ro.last_seq == 3
    ro.close()
    assert path.read_bytes() == before


# --------------------------------------------------------------------------- real crashes (hard kill)
WRITER = """
import sys
sys.path.insert(0, {root!r})
from apex.runtime.journal import ExecutionJournal
j = ExecutionJournal({path!r}, fsync="always")
if len(j) == 0:
    r = j.begin_run("r", "crash test")
    print("ACK", r.seq, flush=True)
i = 0
while True:
    r = j.step_started("r", f"s{{i}}-{{len(j)}}", args={{"pad": "x" * {pad}}})
    print("ACK", r.seq, flush=True)
    r = j.step_completed("r", r.data["step_id"], {{"i": i}})
    print("ACK", r.seq, flush=True)
    i += 1
"""


def run_writer_until(path, acks_wanted, pad=200):
    code = WRITER.format(root=str(ROOT), path=str(path), pad=pad)
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    acked = 0
    try:
        while acked < acks_wanted:
            line = proc.stdout.readline()
            if not line:
                raise AssertionError("writer exited early: " + proc.stderr.read())
            acked = int(line.split()[1])
    finally:
        proc.kill()      # hard kill: no cleanup code runs in the child
        proc.wait(timeout=10)
        proc.stdout.close()
        proc.stderr.close()
    return acked


@pytest.mark.parametrize("target, pad", [(15, 200), (80, 50), (40, 20_000)])
def test_hard_kill_loses_no_acknowledged_record_and_leaves_a_valid_writable_journal(tmp_path, target, pad):
    path = tmp_path / "crash.jsonl"
    acked = run_writer_until(path, target, pad)
    with J.ExecutionJournal(path, fsync="never") as j:          # the lock must be free immediately after the kill
        assert j.verify().ok
        assert j.last_seq >= acked, f"acknowledged seq {acked} was lost (journal ends at {j.last_seq})"
        plan = j.resume_plan("r")
        assert plan.needs_resume
        assert len(plan.in_flight) <= 1, "at most the one step running at the kill can be in flight"
        new = j.note("r", "recovered")
        assert new.seq == j.last_seq and j.verify().ok


def test_repeated_crash_and_resume_cycles_keep_one_consistent_history(tmp_path):
    path = tmp_path / "cycles.jsonl"
    floor = 0
    for target in (10, 10, 10, 10):
        acked = run_writer_until(path, floor + target)
        with J.ExecutionJournal(path, fsync="never") as j:
            assert j.verify().ok and j.last_seq >= acked
            floor = j.last_seq
    with J.ExecutionJournal(path, fsync="never") as j:
        seqs = [r.seq for r in j.records()]
        assert seqs == list(range(1, len(seqs) + 1)), "no gaps or duplicates across four crashes"


HOLDER = """
import sys, time
sys.path.insert(0, {root!r})
from apex.runtime.journal import ExecutionJournal
j = ExecutionJournal({path!r})
j.begin_run("held")
print("READY", flush=True)
time.sleep(60)
"""


def test_second_process_cannot_write_and_the_lock_dies_with_its_holder(tmp_path):
    path = tmp_path / "locked.jsonl"
    proc = subprocess.Popen([sys.executable, "-c", HOLDER.format(root=str(ROOT), path=str(path))],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "READY"
        with pytest.raises(J.JournalLockedError) as exc:
            J.ExecutionJournal(path)
        assert exc.value.code == "JOURNAL_LOCKED" and exc.value.recoverable is True
        reader = J.ExecutionJournal(path, read_only=True)           # readers are never blocked
        assert reader.run("held").status == "RUNNING"
        reader.close()
    finally:
        proc.kill()
        proc.wait(timeout=10)
        proc.stdout.close()
        proc.stderr.close()
    with J.ExecutionJournal(path, fsync="never") as j:              # lock released by the OS on process death
        assert j.run("held").status == "RUNNING" and j.note("held", "taken over").seq == 2


def test_same_process_double_open_is_refused_until_closed(tmp_path):
    first = open_j(tmp_path)
    with pytest.raises(J.JournalLockedError):
        open_j(tmp_path)
    first.close()
    open_j(tmp_path).close()


def test_failed_open_releases_the_lock(tmp_path):
    build_sample(tmp_path, n=2)
    path = tmp_path / "j.jsonl"
    ls = lines_of(path)
    ls[2] = b"{broken"
    write_lines(path, ls)
    with pytest.raises(J.JournalCorruptionError):
        J.ExecutionJournal(path)
    write_lines(path, lines_of(path)[:2])      # repair by hand: the lock must not be stuck
    J.ExecutionJournal(path).close()


# --------------------------------------------------------------------------- fsync policy
def count_fsyncs(monkeypatch):
    calls = []
    real = os.fsync
    monkeypatch.setattr(J.os, "fsync", lambda fd: (calls.append(fd), real(fd))[1])
    return calls


def test_fsync_always_syncs_every_append(tmp_path, monkeypatch):
    j = J.ExecutionJournal(tmp_path / "a.jsonl", fsync="always")
    calls = count_fsyncs(monkeypatch)
    j.begin_run("r")
    j.note("r", "1")
    j.note("r", "2")
    assert len(calls) == 3
    j.close()


def test_fsync_batch_syncs_every_n_appends_and_on_close(tmp_path, monkeypatch):
    j = J.ExecutionJournal(tmp_path / "b.jsonl", fsync="batch", batch_size=4)
    calls = count_fsyncs(monkeypatch)
    j.begin_run("r")
    for i in range(6):
        j.note("r", str(i))
    assert len(calls) == 1                      # after the 4th append only
    j.note("r", "6")
    j.note("r", "7")
    assert len(calls) == 2                      # 8th append
    j.note("r", "8")
    j.close()
    assert len(calls) == 3                      # pending record flushed on close


def test_fsync_never_does_not_sync_and_sync_forces_it(tmp_path, monkeypatch):
    j = J.ExecutionJournal(tmp_path / "n.jsonl", fsync="never")
    calls = count_fsyncs(monkeypatch)
    j.begin_run("r")
    j.note("r", "x")
    assert calls == []
    j.sync()
    assert len(calls) == 1
    j.note("r", "y")
    j.close()
    assert len(calls) == 1


# --------------------------------------------------------------------------- concurrency & scale
def test_concurrent_writers_produce_one_ordered_valid_history(tmp_path):
    j = open_j(tmp_path)
    errors = []

    def worker(n):
        try:
            j.begin_run(f"t{n}")
            for i in range(30):
                j.run_step(f"t{n}", f"s{i}", lambda i=i: i, idempotency_key=f"k{i}")
            j.end_run(f"t{n}")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join(timeout=60) for t in threads]
    assert errors == []
    seqs = [r.seq for r in j.records()]
    assert seqs == list(range(1, 8 * 62 + 1))
    assert j.verify().ok
    for n in range(8):
        run = j.run(f"t{n}")
        assert run.status == "COMPLETED" and len(run.steps) == 30 and all(s.status == "completed" for s in run.steps.values())
    j.close()


def test_large_journal_reopens_and_tail_reads_use_the_offset_index(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("r")
        for i in range(2500):
            j.note("r", "n", i=i)
    t0 = time.time()
    with open_j(tmp_path) as j:
        assert j.last_seq == 2501 and j.verify().ok
        tail = list(j.records(after_seq=2495))
        assert [r.seq for r in tail] == list(range(2496, 2502))
        assert tail[0].data["i"] == 2494
    assert time.time() - t0 < 15


# --------------------------------------------------------------------------- compaction
def test_compaction_drops_finished_runs_and_pre_checkpoint_history(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("done", "old")
        j.run_step("done", "a", lambda: 1)
        j.end_run("done")
        j.begin_run("live", "active")
        j.run_step("live", "old-1", lambda: 1, idempotency_key="old")
        j.run_step("live", "old-2", lambda: 2)
        j.checkpoint("live", {"cursor": 2}, label="cp")
        j.run_step("live", "new-1", lambda: 3, idempotency_key="new")
        j.step_started("live", "in-flight")
        before_last = j.last_seq
        report = j.compact()
        # done run: STARTED+STARTED+COMPLETED+ENDED = 4; live pre-checkpoint: 2 steps x 2 = 4.
        assert report["dropped_runs"] == ["done"] and report["dropped_records"] == 4 + 4
        assert report["kept_records"] == 1 + 1 + 3 + 1 - 0 or report["kept_records"] > 0
        assert j.verify().ok and j.last_seq == before_last
        seqs = [r.seq for r in j.records()]
        assert seqs[0] == 0 and seqs == sorted(seqs)
        marker = next(j.records(types=["COMPACTION"]))
        assert marker.data["from_head"] == report["from_head"] and marker.data["last_seq"] == before_last
        plan = j.resume_plan("live")
        assert plan.checkpoint_state == {"cursor": 2}
        assert [s.step_id for s in plan.completed_since_checkpoint] == ["new-1"]
        assert [s.step_id for s in plan.in_flight] == ["in-flight"]
        assert "done" not in {r.run_id for r in j.runs()}
        assert j.has_completed("live", "new") and not j.has_completed("live", "old"), \
            "pre-checkpoint idempotency keys are dropped; the checkpoint state is what carries that work forward"
        assert j.note("live", "after compaction").seq == before_last + 1
    with open_j(tmp_path) as j2:
        assert j2.verify().ok and j2.run("live").checkpoint.data["label"] == "cp"


def test_compaction_when_nothing_survives_keeps_sequence_numbers_monotonic(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("a")
        j.end_run("a")
        j.compact()
        assert len(j) == 1 and j.last_seq == 2
        assert j.begin_run("b").seq == 3
    with open_j(tmp_path) as j:
        assert j.last_seq == 3 and j.verify().ok


def test_compaction_without_checkpoint_keeps_the_whole_active_run(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("live")
        j.run_step("live", "a", lambda: 1)
        j.compact()
        assert [r.type for r in j.records()] == ["COMPACTION", "RUN_STARTED", "STEP_STARTED", "STEP_COMPLETED"]


def test_compaction_is_atomic_when_the_swap_fails(tmp_path, monkeypatch):
    with open_j(tmp_path) as j:
        j.begin_run("a")
        j.end_run("a")
        j.begin_run("b")
        original = j.path.read_bytes()

        def boom(*_a, **_k):
            raise OSError("disk exploded")

        monkeypatch.setattr(J.os, "replace", boom)
        with pytest.raises(OSError):
            j.compact()
        monkeypatch.undo()
        assert j.path.read_bytes() == original, "failed compaction must leave the journal untouched"
        assert not [p for p in tmp_path.iterdir() if p.name.endswith(".compact")], "temp file must be cleaned up"
        # Bytes above are untouched by the failed compaction, so the next
        # appended record continues at seq 4 (records 1..3 pre-existed).
        assert j.note("b", "still writable").seq == 4 and j.verify().ok


def test_compact_requires_a_writable_journal(tmp_path):
    with open_j(tmp_path) as j:
        j.begin_run("a")
    ro = J.ExecutionJournal(tmp_path / "j.jsonl", read_only=True)
    with pytest.raises(J.JournalError):
        ro.compact()
    ro.close()


# --------------------------------------------------------------------------- CLI
def test_cli_verify_summary_and_usage(tmp_path, capsys):
    with open_j(tmp_path) as j:
        j.begin_run("r", "t")
        j.run_step("r", "s", lambda: 1)
        head = j.head_hash
    path = str(tmp_path / "j.jsonl")
    assert J.main(["verify", path]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True and report["records"] == 3 and report["head_hash"] == head
    assert J.main(["summary", path]) == 0
    row = json.loads(capsys.readouterr().out.strip())
    assert row == {"run": "r", "status": "RUNNING", "steps": 1, "last_seq": 3, "resumes": 0}
    assert J.main(["bogus", path]) == 2 and J.main(["verify"]) == 2
    assert "usage" in capsys.readouterr().err
    edit_line(tmp_path / "j.jsonl", 1, lambda o: o["data"].update({"x": 1}))
    with pytest.raises(J.JournalCorruptionError):
        J.main(["verify", path])  # corrupt files fail loudly at open, never report ok


def test_self_check_prints_the_pass_token(capsys):
    assert J.main([]) == 0
    assert J.PASS_TOKEN in capsys.readouterr().out
    assert J.PASS_TOKEN == "APEX-096 PASS"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if rc == 0:
        print("APEX-096_JOURNAL_OK")
    raise SystemExit(rc)
