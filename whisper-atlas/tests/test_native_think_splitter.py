"""Verify marker chunk boundaries and native HTTP response contracts."""
import http.client
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.api.app import UnifiedAtlasServer
from atlas.native.text.think_splitter import ReasoningSplitter, split_reasoning


class ReasoningSplitterTests(unittest.TestCase):
    def test_all_marker_splits_preserve_channel_order_and_unicode(self):
        source = "pre<think>one</think>mid<think>\u03b2</think>post"
        for split in range(len(source) + 1):
            with self.subTest(split=split):
                fields = {"content": "", "reasoning_content": ""}
                for field, text in split_reasoning((source[:split], source[split:])):
                    fields[field] += text
                self.assertEqual(fields, {"content": "premidpost", "reasoning_content": "one\u03b2"})

    def test_streams_reasoning_before_closure_and_keeps_truncated_text(self):
        parser = ReasoningSplitter()
        self.assertEqual(list(parser.feed("<thi")), [])
        self.assertEqual(list(parser.feed("nk>first</thi")), [("reasoning_content", "first")])
        self.assertEqual(list(parser.finish()), [("reasoning_content", "</thi")])
        self.assertEqual(list(split_reasoning(["plain <th", "i"])), [("content", "plain "), ("content", "<thi")])
        self.assertEqual(list(split_reasoning(["text </think>"])), [("content", "text </think>")])

    def test_live_native_sse_and_json_have_matching_fields(self):
        chunks = ["<th", "ink>alpha", " beta</th", "ink>answer"]
        log = []
        runtime = SimpleNamespace(
            load_model=lambda _: SimpleNamespace(model=object()),
            generate_chat_stream=lambda *_args, **_kwargs: iter(chunks),
            log=lambda *args: log.append(args),
        )
        with UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard") as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                bodies = {}
                for mode in (False, True):
                    conn = http.client.HTTPConnection(*server.server_address, timeout=5)
                    try:
                        body = json.dumps({
                            "model": "native-fixture", "messages": [{"role": "user", "content": "test"}],
                            "stream": mode,
                        })
                        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
                        response = conn.getresponse()
                        self.assertEqual(response.status, 200)
                        bodies[mode] = response.read()
                    finally:
                        conn.close()
            finally:
                server.shutdown()
                worker.join(5)

        message = json.loads(bodies[False])["choices"][0]["message"]
        self.assertEqual(message, {"role": "assistant", "reasoning_content": "alpha beta", "content": "answer"})
        frames = [line[6:] for line in bodies[True].splitlines() if line.startswith(b"data: ")]
        self.assertEqual(frames[-1], b"[DONE]")
        choices = [json.loads(frame)["choices"][0] for frame in frames[:-1]]
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        for field in ("reasoning_content", "content"):
            self.assertEqual("".join(choice["delta"].get(field, "") for choice in choices), message[field])
        self.assertEqual(log, [])
