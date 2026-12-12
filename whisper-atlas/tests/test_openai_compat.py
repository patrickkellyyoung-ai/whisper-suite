"""ATLAS-176: OpenAI SDK / HTTP streaming integration test against a LIVE local server.

A real ``ThreadingHTTPServer`` (shipped ``AtlasHTTPServer`` + ``atlas.api.openai_http`` mounting) listens on
127.0.0.1 on an ephemeral port.  ``GET /v1/models`` is backed by a real ``ModelRegistry`` and
``POST /v1/chat/completions`` streams greedy tokens from the real golden model running on the CUDA device.
Clients: the official ``openai`` Python SDK and raw ``http.client``.

Token text is ``<id>`` per token (the golden fixture has no tokenizer; the chat prompt is fed byte-level).
Expected content comes from an independent path: ``TorchCudaModel.generate_greedy``.

Run: python tests/test_openai_compat.py   (prints "ATLAS-176 PASS")
"""
from __future__ import annotations

import http.client
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
MODEL_DIR = GOLDEN / "single_safetensors"
ALIAS = "golden-llama-tiny"


def prompt_ids(prompt: str) -> list[int]:
    return list(prompt.encode("utf-8"))  # byte-level: every id < 256 for the 256-token golden vocab


def tok_text(i: int) -> str:
    return f"<{i}>"


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class LiveServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from openai import OpenAI

        from atlas.api.openai_http import create_openai_server
        from atlas.backends.torch_cuda_model import TorchCudaModel
        from atlas.registry import ModelRegistry
        from atlas.sources.factory import open_tensor_source

        cls._tmp = tempfile.TemporaryDirectory()
        cls.registry = ModelRegistry(db_path=str(Path(cls._tmp.name) / "reg.db"))
        cls.registry.register_model(str(MODEL_DIR), alias=ALIAS)
        cls.src = open_tensor_source(MODEL_DIR)
        cls.model = TorchCudaModel.from_source(cls.src, device="cuda:0")

        cls.hook_lock = threading.Lock()
        cls.on_token = None        # optional callback(index) used by individual tests
        cls.generated = []         # (prompt, count) bookkeeping for disconnect test

        def generate(prompt: str, params: dict):
            ids = prompt_ids(prompt)
            n = max(0, min(int(params["max_tokens"]), 64))
            produced = 0
            try:
                for i in range(n):
                    logits = cls.model.forward(ids)[-1]
                    nxt = int(torch.argmax(logits).item())
                    ids.append(nxt)
                    produced += 1
                    yield tok_text(nxt)
                    hook = cls.on_token
                    if hook:
                        hook(i)
            finally:
                with cls.hook_lock:
                    cls.generated.append((prompt, produced))

        cls.server = create_openai_server("127.0.0.1", 0, model_provider=cls.registry, generate_fn=generate)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = OpenAI(base_url=f"http://127.0.0.1:{cls.port}/v1", api_key="not-needed", max_retries=0, timeout=30)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.client.close()
        except Exception:
            pass
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(5)
        del cls.model
        cls.src.close()
        cls._tmp.cleanup()
        torch.cuda.empty_cache()

    def setUp(self):
        type(self).on_token = None

    # -- helpers -------------------------------------------------------------------
    @classmethod
    def expected_text(cls, content: str, n: int) -> str:
        from atlas.api.routes_openai import format_chat_prompt
        ids = prompt_ids(format_chat_prompt([{"role": "user", "content": content}]))
        return "".join(tok_text(t) for t in cls.model.generate_greedy(ids, n))

    def raw(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(method, path, body=body, headers=headers or {})
        return conn, conn.getresponse()

    # -- /v1/models ----------------------------------------------------------------
    def test_models_list_via_openai_sdk(self):
        page = self.client.models.list()
        ids = [m.id for m in page.data]
        self.assertEqual(ids, [ALIAS])
        self.assertEqual(page.data[0].object, "model")
        self.assertEqual(page.data[0].owned_by, "atlas")
        self.assertGreater(page.data[0].created, 1_600_000_000)

    def test_models_raw_http_shape_and_retrieve(self):
        conn, r = self.raw("GET", "/v1/models")
        body = json.loads(r.read()); conn.close()
        self.assertEqual((r.status, body["object"]), (200, "list"))
        self.assertTrue(r.getheader("Content-Type", "").startswith("application/json"))
        one = self.client.models.retrieve(ALIAS)
        self.assertEqual(one.id, ALIAS)

    def test_unknown_model_is_openai_404(self):
        from openai import NotFoundError
        with self.assertRaises(NotFoundError) as cm:
            self.client.models.retrieve("nope")
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(cm.exception.body["code"] if isinstance(cm.exception.body, dict) and "code" in cm.exception.body
                         else cm.exception.code, "model_not_found")

    # -- streaming chat completions ---------------------------------------------------
    def test_sdk_stream_gives_incremental_chunks_then_done_with_real_model_tokens(self):
        stream = self.client.chat.completions.create(
            model=ALIAS, messages=[{"role": "user", "content": "hi"}], stream=True, max_tokens=8)
        chunks = list(stream)
        content = [c.choices[0].delta.content for c in chunks if c.choices and c.choices[0].delta.content]
        self.assertEqual(len(content), 8)                              # one chunk per generated token
        self.assertEqual("".join(content), self.expected_text("hi", 8))  # == independent greedy decode
        self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")
        self.assertTrue(all(c.object == "chat.completion.chunk" for c in chunks))
        self.assertEqual(len({c.id for c in chunks}), 1)
        self.assertTrue(all(c.model == ALIAS for c in chunks))

    def test_raw_sse_wire_format_and_done_sentinel(self):
        body = json.dumps({"model": ALIAS, "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 5})
        conn, r = self.raw("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        self.assertEqual(r.status, 200)
        self.assertTrue(r.getheader("Content-Type").startswith("text/event-stream"))
        self.assertEqual(r.getheader("Cache-Control"), "no-cache")
        text = r.read().decode(); conn.close()
        events = [e for e in text.split("\n\n") if e]
        self.assertTrue(all(e.startswith("data: ") for e in events))
        self.assertEqual(events[-1], "data: [DONE]")
        parsed = [json.loads(e[6:]) for e in events[:-1]]
        self.assertEqual(len(parsed), 5 + 1)                            # 5 token chunks + final stop chunk
        self.assertEqual(parsed[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(parsed[-1]["choices"][0]["delta"], {})
        self.assertTrue(all(p["choices"][0]["finish_reason"] is None for p in parsed[:-1]))

    def test_chunks_really_arrive_before_generation_finishes(self):
        """Server blocks after token 2 until the client has already READ chunk 2: impossible if buffered."""
        saw_two = threading.Event()
        released = threading.Event()

        def hook(i):
            if i == 1:
                released.set() if saw_two.wait(10) else None
        type(self).on_token = hook
        stream = self.client.chat.completions.create(
            model=ALIAS, messages=[{"role": "user", "content": "hi"}], stream=True, max_tokens=6)
        got, t0 = 0, time.monotonic()
        for c in stream:
            if c.choices[0].delta.content:
                got += 1
                if got == 2:
                    saw_two.set()
        self.assertTrue(released.is_set(), "server never saw the client read chunk 2 mid-stream: response was buffered")
        self.assertEqual(got, 6)
        self.assertLess(time.monotonic() - t0, 10)

    def test_non_stream_json_matches_streamed_text(self):
        r = self.client.chat.completions.create(model=ALIAS, messages=[{"role": "user", "content": "hi"}], max_tokens=6)
        self.assertEqual(r.object, "chat.completion")
        self.assertEqual(r.choices[0].finish_reason, "stop")
        self.assertEqual(r.choices[0].message.content, self.expected_text("hi", 6))

    def test_four_concurrent_streaming_sdk_clients_get_their_own_tokens(self):
        prompts = ["hi", "hello world", "abc", "zzz zzz zzz"]
        out: dict[str, str] = {}

        def run(p):
            s = self.client.chat.completions.create(model=ALIAS, messages=[{"role": "user", "content": p}], stream=True, max_tokens=8)
            out[p] = "".join(c.choices[0].delta.content or "" for c in s)
        ts = [threading.Thread(target=run, args=(p,)) for p in prompts]
        [t.start() for t in ts]; [t.join(60) for t in ts]
        for p in prompts:
            self.assertEqual(out.get(p), self.expected_text(p, 8), p)

    def test_client_disconnect_stops_generation(self):
        before = len(self.generated)
        body = json.dumps({"model": ALIAS, "messages": [{"role": "user", "content": "bye"}], "stream": True, "max_tokens": 64})
        conn, r = self.raw("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        r.fp.readline()   # first event line: stream is live
        sock = r.fp.raw._sock             # Connection: close -> the response owns the socket
        sock.shutdown(socket.SHUT_RDWR)   # really hang up mid-stream
        r.close(); conn.close()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and len(self.generated) == before:
            time.sleep(0.05)
        self.assertGreater(len(self.generated), before, "server never finished the abandoned request")
        prompt, produced = self.generated[-1]
        self.assertLess(produced, 64, "generation kept running for a disconnected client")

    # -- errors / limits ---------------------------------------------------------------
    def test_bad_requests_get_openai_error_envelopes(self):
        h = {"Content-Type": "application/json"}
        cases = [
            ("not json", 400, "invalid_json"),
            (json.dumps({"model": ALIAS}), 400, "invalid_request"),
            (json.dumps({"model": ALIAS, "messages": []}), 400, "invalid_request"),
            (json.dumps({"model": ALIAS, "messages": [{"role": "user"}]}), 400, "invalid_request"),
            (json.dumps({"model": ALIAS, "messages": [{"role": "user", "content": "x"}], "max_tokens": "many"}), 400, "invalid_request"),
            (json.dumps([1, 2]), 400, "invalid_request"),
        ]
        for body, status, code in cases:
            conn, r = self.raw("POST", "/v1/chat/completions", body, h)
            data = json.loads(r.read()); conn.close()
            self.assertEqual(r.status, status, body)
            self.assertEqual(data["error"]["code"], code, body)
            self.assertIn("message", data["error"])

    def test_oversize_body_and_unknown_route_and_health(self):
        big = json.dumps({"messages": [{"role": "user", "content": "x" * (1024 * 1024 + 10)}]})
        conn, r = self.raw("POST", "/v1/chat/completions", big, {"Content-Type": "application/json"})
        self.assertEqual(r.status, 413); r.read(); conn.close()
        conn, r = self.raw("POST", "/v1/nope", "{}", {"Content-Type": "application/json"})
        self.assertEqual(r.status, 404); r.read(); conn.close()
        conn, r = self.raw("GET", "/health")
        self.assertEqual(json.loads(r.read())["status"], "ok"); conn.close()

    def test_sdk_surfaces_bad_request_as_exception(self):
        from openai import BadRequestError
        with self.assertRaises(BadRequestError):
            self.client.chat.completions.create(model=ALIAS, messages=[], max_tokens=4)


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not res.wasSuccessful():
        print("ATLAS-176 FAIL")
        return 1
    if not HAS_CUDA or res.skipped:
        print("ATLAS-176 SKIPPED (no CUDA): not a pass")
        return 1
    print(f"ATLAS-176 PASS ({res.testsRun} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
