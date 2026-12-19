"""Page-lock, byte integrity, and live HTTP SSE tests."""
import http.client
import io
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.api.app import UnifiedAtlasServer
from atlas.native.perf.sse_ring_buffer import SSERingBuffer


class SSERingBufferTests(unittest.TestCase):
    def test_pinned_wraparound_rejects_overflow_without_partial_enqueue(self):
        output = io.BytesIO()
        with SSERingBuffer(11) as ring:
            self.assertTrue(ring.try_write(b"data:"))
            self.assertEqual(ring.drain(output), 5)
            self.assertTrue(ring.try_write(b" hello!\n\n"))
            self.assertFalse(ring.try_write(b"lost"))
            self.assertEqual(ring.drain(output), 9)
            self.assertEqual(ring.drain(output), 0)
            self.assertEqual(output.getvalue(), b"data: hello!\n\n")

    def test_partial_write_then_stall_preserves_unsent_bytes(self):
        class ShortWriter(io.BytesIO):
            def write(self, data):
                if self.tell() == 0:
                    return super().write(data[:3])
                return 0

        with SSERingBuffer(16) as ring:
            ring.try_write(b"abcdef")
            partial = ShortWriter()
            with self.assertRaises(BlockingIOError):
                ring.drain(partial)
            rest = io.BytesIO()
            self.assertEqual(ring.drain(rest), 3)
            self.assertEqual(partial.getvalue() + rest.getvalue(), b"abcdef")

    def test_busy_socket_does_not_hold_producer_state_lock(self):
        entered, release = threading.Event(), threading.Event()
        pending = []

        class GatedWriter(io.BytesIO):
            def write(self, data):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("test did not release the consumer")
                return super().write(data)

        with SSERingBuffer(8) as ring:
            ring.try_write(b"abc")
            output = GatedWriter()
            worker = threading.Thread(target=lambda: pending.append(ring.drain(output)))
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(ring.try_write(b"defgh"))
                self.assertFalse(ring.try_write(b"!"))
                self.assertFalse(release.is_set())
            finally:
                release.set()
                worker.join(6)
            self.assertEqual(pending, [3])
            self.assertEqual(ring.drain(output), 5)
            self.assertEqual(output.getvalue(), b"abcdefgh")

    def test_live_native_http_keeps_utf8_content_and_terminal_events(self):
        tokens = ["line one\nline two", "\u2603" * 4000, "last"]
        consumed = threading.Event()
        advance = threading.Event()
        errors = []

        def generate(*_args, **_kwargs):
            yield tokens[0]
            if not advance.wait(5):
                raise TimeoutError("first event was not flushed before generating more")
            yield from tokens[1:]
            consumed.set()

        runtime = SimpleNamespace(
            load_model=lambda _: SimpleNamespace(model=object()),
            generate_chat_stream=generate,
            log=lambda *args: errors.append(args),
        )
        with UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard") as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                with_socket = http.client.HTTPConnection(*server.server_address, timeout=5)
                try:
                    body = json.dumps({"model": "transport-fixture", "messages": [{"role": "user", "content": "test"}], "stream": True})
                    with_socket.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
                    response = with_socket.getresponse()
                    self.assertEqual(response.status, 200)
                    self.assertIn("text/event-stream", response.getheader("Content-Type"))
                    first = response.readline()
                    self.assertTrue(first.startswith(b"data: "))
                    self.assertEqual(json.loads(first[6:])["choices"][0]["delta"]["content"], tokens[0])
                    advance.set()
                    rest = response.read().splitlines()
                finally:
                    with_socket.close()
            finally:
                advance.set()
                server.shutdown()
                worker.join(5)

        frames = [line[6:] for line in rest if line.startswith(b"data: ")]
        self.assertEqual(frames[-1], b"[DONE]")
        choices = [json.loads(frame)["choices"][0] for frame in frames[:-1]]
        self.assertEqual([choice["delta"]["content"] for choice in choices[:-1]], tokens[1:])
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertTrue(consumed.is_set())
        self.assertEqual(errors, [])
