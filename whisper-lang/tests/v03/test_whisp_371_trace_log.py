"""WHISP-371: trace persistence, validation, filtering and concurrency."""

from __future__ import annotations

import json
import sys
import threading
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.trace_log import TraceError, TraceRecorder, read_trace

PASS_TOKEN = "WHISP-371 PASS"


@pytest.fixture
def local_tmp_path():
    """Yield a unique file prefix in the existing, writable test directory."""
    path = Path(__file__).parent / f".whisp-371-{uuid.uuid4().hex}"
    try:
        yield path
    finally:
        for artifact in path.parent.glob(path.name + "-*"):
            artifact.unlink(missing_ok=True)


def test_records_prompts_tools_timings_and_resumes_sequence(local_tmp_path: Path) -> None:
    tmp_path = local_tmp_path
    trace_path = tmp_path.with_name(tmp_path.name + "-run.jsonl")
    with TraceRecorder(trace_path, trace_id="trace-abc", text_filter=lambda text: text.replace("secret", "[redacted]")) as trace:
        prompt = trace.record_prompt("use secret", model="atlas-local", request_id="req-1")
        tool = trace.record_tool_call("lookup", {"key": "x"}, result={"count": 2}, duration_ms=4.5)
        timing = trace.record_timing("completion", 12.25, tokens=9)
        assert (prompt.sequence, tool.sequence, timing.sequence) == (1, 2, 3)
        assert prompt.data["prompt"] == "use [redacted]"

    resumed = TraceRecorder(trace_path, trace_id="trace-abc", clock_ns=lambda: 99)
    next_event = resumed.record("checkpoint", state={"ready": True})
    resumed.close()
    events = list(read_trace(trace_path))
    assert [event.sequence for event in events] == [1, 2, 3, 4]
    assert events[0].trace_id == "trace-abc" and events[0].data["model"] == "atlas-local"
    assert events[1].kind == "tool_call" and events[1].data["result"] == {"count": 2}
    assert events[2].data["duration_ms"] == 12.25 and events[2].data["tokens"] == 9
    assert next_event.timestamp_ns == 99
    with pytest.raises(TraceError, match="closed"):
        resumed.record("late")


def test_concurrent_threads_append_contiguous_records(local_tmp_path: Path) -> None:
    tmp_path = local_tmp_path
    path = tmp_path.with_name(tmp_path.name + "-concurrent.jsonl")
    recorder = TraceRecorder(path, trace_id="parallel")
    failures: list[BaseException] = []

    def write_range(start: int) -> None:
        try:
            for number in range(start, start + 25):
                recorder.record("worker", number=number)
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=write_range, args=(i * 25,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    recorder.close()
    assert not failures
    events = list(read_trace(path))
    assert len(events) == 100
    assert [event.sequence for event in events] == list(range(1, 101))
    assert {event.data["number"] for event in events} == set(range(100))


def test_bad_values_and_corrupt_records_are_rejected(local_tmp_path: Path) -> None:
    tmp_path = local_tmp_path
    path = tmp_path.with_name(tmp_path.name + "-strict.jsonl")
    recorder = TraceRecorder(path, max_event_bytes=256)
    recorder.record("ok", value=1)
    before = path.read_bytes()
    with pytest.raises(TraceError, match="finite"):
        recorder.record("invalid", value=float("nan"))
    assert path.read_bytes() == before
    with pytest.raises(TraceError, match="exceeds"):
        recorder.record("too_large", text="x" * 500)
    assert path.read_bytes() == before
    recorder.close()

    path.write_bytes(before + b'{"truncated":')
    with pytest.raises(TraceError) as error:
        list(read_trace(path))
    assert error.value.code == "TRUNCATED_RECORD" and error.value.line_number == 2


def main() -> None:
    # Run the same behavioral tests from a normal CLI invocation without
    # leaving trace outputs in the source tree.
    scratch = Path(__file__).parent / f".whisp-371-cli-{uuid.uuid4().hex}"
    try:
        test_records_prompts_tools_timings_and_resumes_sequence(scratch)
        test_concurrent_threads_append_contiguous_records(scratch)
        test_bad_values_and_corrupt_records_are_rejected(scratch)
    finally:
        for artifact in scratch.parent.glob(scratch.name + "-*"):
            artifact.unlink(missing_ok=True)
    print(PASS_TOKEN)


if __name__ == "__main__":
    main()
