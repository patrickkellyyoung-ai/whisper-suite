"""WHISP-168 acceptance tests: demo app 3 — concurrent async/channel HTTP utility.

``examples/async_fetcher.wh`` is written in the Whisper async surface (``async fn`` / ``await`` /
``Channel<T>`` / ``TaskGroup``), which the current tree-walking VM cannot execute yet.  So the
tests do two things:

1. check the program itself — documented run plan, required declarations, balanced delimiters, no
   stub markers, and the plan constants agreeing with the code;
2. **execute the plan the file declares** (max-inflight, timeout, request count, path template,
   failing index) against a real ``http.server`` on localhost, using the project's real runtime
   pieces: ``whisper_lang.runtime.channels.TaskGroup``/``BoundedChannel`` and
   ``whisper_lang.stdlib.http_lib.get``.  The server records the true peak concurrency, so the
   demo's bounded-concurrency claim is measured, not asserted.
"""
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.runtime.channels import BoundedChannel, ChannelClosedError, TaskGroup
from whisper_lang.stdlib import http_lib

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "async_fetcher.wh"
PLAN_RE = re.compile(r"^\s*//\s*@demo-plan\s+([a-z-]+)=(\S+)\s*$", re.MULTILINE)


def read_source() -> str:
    assert EXAMPLE.exists(), f"missing demo {EXAMPLE}"
    return EXAMPLE.read_text(encoding="utf-8")


def read_plan() -> dict:
    plan = {key: value for key, value in PLAN_RE.findall(read_source())}
    assert plan, "examples/async_fetcher.wh must declare a @demo-plan block"
    return plan


# --------------------------------------------------------------------------- the program itself
def test_program_declares_the_async_surface_and_types():
    source = read_source()
    for needle in ("async fn fetch_one", "async fn run_batch", "async fn main",
                   "await http.get", "await out.send", "await out.recv",
                   "struct Job", "struct Outcome", "struct Summary",
                   "Result<Outcome, str>", "TaskGroup", "Channel<Outcome>",
                   "match response", "fn main() -> i64"):
        assert needle in source, f"demo is missing {needle!r}"


def test_program_has_no_stubs_or_placeholders():
    source = read_source()
    lowered = source.lower()
    for marker in ("todo", "fixme", "not implemented", "unimplemented", "pass  //", "stub", "xxx"):
        assert marker not in lowered, f"demo contains placeholder marker {marker!r}"
    assert "return 0\n}\n" in source, "main must end with a real return"
    assert source.count("fn ") >= 6, "the demo must contain its helper functions"


def test_program_delimiters_are_balanced():
    source = read_source()
    # strings first (they can contain "//", e.g. the base URL), then comments; text inside either
    # must not be counted as code
    without_strings = re.sub(r'"(?:[^"\\]|\\.)*"', '""', source)
    without_strings = re.sub(r"//[^\n]*", "", without_strings)
    for opener, closer in (("{", "}"), ("(", ")"), ("[", "]")):
        assert without_strings.count(opener) == without_strings.count(closer), (
            f"unbalanced {opener}{closer}: {without_strings.count(opener)} vs {without_strings.count(closer)}"
        )
    assert without_strings.count('"') % 2 == 0, "unterminated string literal"


def test_plan_constants_match_the_code():
    plan = read_plan()
    source = read_source()
    assert plan["max-inflight"] == "4"
    assert "MAX_INFLIGHT: i64 = 4" in source
    assert int(plan["request-timeout-ms"]) == 2000
    assert "REQUEST_TIMEOUT_MS: i64 = 2000" in source
    assert int(plan["requests"]) == 12
    assert "BATCH_SIZE: i64 = 12" in source
    assert plan["path"] == "/item/{n}"
    assert '"/item/"' in source, "the URL template in the code must match the plan"


# ------------------------------------------------------------------ executable plan against a server
class _State:
    def __init__(self, failing_index: int) -> None:
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.served = 0
        self.failing_index = failing_index


@pytest.fixture()
def live_server():
    plan = read_plan()
    state = _State(int(plan["failing-index"]))
    body_size = 40

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802 - http.server contract
            with state.lock:
                state.in_flight += 1
                state.peak = max(state.peak, state.in_flight)
                state.served += 1
            try:
                time.sleep(0.05)                      # make overlap observable
                match = re.fullmatch(r"/item/(\d+)", self.path)
                if not match:
                    self.send_response(404)
                    payload = b"not found"
                elif int(match.group(1)) == state.failing_index:
                    self.send_response(500)
                    payload = b"boom"
                else:
                    self.send_response(200)
                    payload = json.dumps({"n": int(match.group(1)), "pad": "x" * body_size}).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            finally:
                with state.lock:
                    state.in_flight -= 1

        def log_message(self, *args):               # keep the test output clean
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_declared_plan_runs_with_bounded_concurrency_and_collects_every_outcome(live_server):
    plan = read_plan()
    (host, port), state = live_server
    count = int(plan["requests"])
    limit = int(plan["max-inflight"])
    timeout_s = int(plan["request-timeout-ms"]) / 1000.0
    failing = int(plan["failing-index"])

    channel: BoundedChannel = BoundedChannel(limit)
    outcomes = []

    def collect() -> None:
        for _ in range(count):
            outcomes.append(channel.recv(timeout=timeout_s * 4))

    collector = threading.Thread(target=collect, daemon=True)
    collector.start()

    started = time.time()
    with TaskGroup(max_workers=limit) as group:
        for index in range(count):
            url = f"http://{host}:{port}" + plan["path"].replace("{n}", str(index))

            def worker(cancel_event, url=url, index=index):
                if cancel_event.is_set():
                    return None
                reply = http_lib.get(url, timeout=timeout_s)
                ok = reply.is_ok() and reply.value.status_code == int(plan["expected-status"])
                channel.send({"index": index, "ok": ok,
                              "status": reply.value.status_code if reply.is_ok() else 0,
                              "bytes": len(reply.value.body) if reply.is_ok() else 0})
                return ok

            group.spawn(worker)

    collector.join(timeout=timeout_s * 6)
    channel.close()
    elapsed = time.time() - started

    assert len(outcomes) == count, f"collector received {len(outcomes)} of {count} outcomes"
    assert sorted(o["index"] for o in outcomes) == list(range(count)), "every job must be accounted for"
    assert state.served == count
    assert 1 <= state.peak <= limit, f"peak in-flight {state.peak} must respect max-inflight {limit}"
    assert state.peak > 1, "the utility must actually overlap requests"

    failures = [o for o in outcomes if not o["ok"]]
    assert len(failures) == 1 and failures[0]["index"] == failing, failures
    assert failures[0]["status"] in (0, 500), "a 500 is reported as a failed outcome, not a crash"
    successes = [o for o in outcomes if o["ok"]]
    assert len(successes) == count - 1
    assert all(o["bytes"] > 0 for o in successes), "successful bodies must be non-empty"
    assert elapsed < timeout_s * count, "requests must run concurrently, not one after another"


def test_connection_errors_are_reported_as_failed_outcomes():
    """A dead port must produce Err -> failed outcome, never an exception escaping the worker."""
    channel: BoundedChannel = BoundedChannel(2)
    results = []

    with TaskGroup(max_workers=2) as group:
        def worker(cancel_event):
            reply = http_lib.get("http://127.0.0.1:9/nope", timeout=0.5)
            assert reply.is_err(), "connecting to a closed port must yield Err"
            channel.send({"ok": False, "status": 0, "code": reply.error.code})
            return False

        group.spawn(worker)
        group.spawn(worker)

    for _ in range(2):
        results.append(channel.recv(timeout=5))
    channel.close()
    assert len(results) == 2
    assert all(not r["ok"] and r["status"] == 0 for r in results)
    assert all(r["code"] in ("CONNECTION_ERROR", "TIMEOUT", "UNKNOWN") for r in results)


def test_channel_bounds_block_instead_of_dropping_outcomes():
    """The demo relies on a bounded channel holding every outcome; nothing may be lost."""
    channel: BoundedChannel = BoundedChannel(1)
    received = []

    def slow_consumer():
        for _ in range(3):
            received.append(channel.recv(timeout=5))

    consumer = threading.Thread(target=slow_consumer, daemon=True)
    consumer.start()
    for value in range(3):
        channel.send(value, timeout=5)          # capacity 1: these must wait, not fail
    consumer.join(timeout=5)
    channel.close()

    assert received == [0, 1, 2]
    with pytest.raises(ChannelClosedError):
        channel.send(99, timeout=0.2)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-168 PASS: async fetcher plan executed against a live server with bounded concurrency")
    raise SystemExit(rc)
