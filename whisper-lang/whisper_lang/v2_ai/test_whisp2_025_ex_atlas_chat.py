import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import pytest

from whisper_lang.v2_ai.ex_atlas_chat import stream_chat
from whisper_lang.vm.full_runtime import WhisperRuntimeError


@pytest.fixture
def atlas_stream():
    first_emitted = Event()
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, payload))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(delta, finish=None):
                event = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()

            send({"role": "assistant"})
            send({"content": "first"})
            if payload["model"] == "truncated":
                return
            if not first_emitted.wait(timeout=3):
                self.wfile.write(b'data: {"error":"first fragment was not delivered incrementally"}\n\n')
                return
            send({"content": " second\N{EM DASH}done"}, "stop")
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", first_emitted, calls
    finally:
        first_emitted.set()
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


def test_whisper_chat_emits_each_openai_delta_before_next_chunk(atlas_stream):
    endpoint, first_emitted, calls = atlas_stream
    fragments = []

    def consume(text):
        fragments.append(text)
        if text == "first":
            first_emitted.set()

    assert stream_chat("model", "hello", consume, endpoint=endpoint, timeout=5) == 2
    assert fragments == ["first", " second\N{EM DASH}done"]
    assert calls == [("/v1/chat/completions", {
        "model": "model", "messages": [{"role": "user", "content": "hello"}], "stream": True,
    })]


def test_truncated_reply_preserves_partial_fragment_and_reports_failure(atlas_stream):
    endpoint, _, _ = atlas_stream
    fragments = []
    with pytest.raises(WhisperRuntimeError, match="ended before a completion marker"):
        stream_chat("truncated", "hello", fragments.append, endpoint=endpoint)
    assert fragments == ["first"]
