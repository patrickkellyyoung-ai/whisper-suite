"""Live OpenAI/Ollama streaming from the original Q4_K GGUF, never copied."""
import hashlib
import http.client
import json
import sys
import threading
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from atlas.api.app import UnifiedAtlasServer
from atlas.api.runtime_phase2 import Phase2RuntimeManager

FIXTURE = ROOT / "fixtures" / "golden_llama_q4k" / "model_q4_k.gguf"
REFERENCE = FIXTURE.parent / "reference_outputs.json"


@unittest.skipUnless(torch.cuda.is_available(), "requires real CUDA inference")
class ServerGgufLiveTests(unittest.TestCase):
    def setUp(self):
        self.original_hash = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
        self.original_stat = (FIXTURE.stat().st_size, FIXTURE.stat().st_mtime_ns)
        self.original_files = sorted(path.name for path in FIXTURE.parent.iterdir())
        self.db_path = ROOT / "state" / "qa" / f"server_gguf_live-{uuid.uuid4().hex}.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.addCleanup(self._remove_registry)
        self.runtime = Phase2RuntimeManager(db_path=self.db_path)
        self.server = UnifiedAtlasServer(("127.0.0.1", 0), self.runtime, ROOT / "dashboard")
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        self.thread.start()
        self.addCleanup(self._close_server)
        registered = self._post_json("/v1/atlas/register", {"path": str(FIXTURE), "alias": "q4k-live"})
        self.assertEqual(Path(registered["path"]).resolve(), FIXTURE.resolve())
        self._post_json("/v1/atlas/models/q4k-live/load", {"device": "cuda:0"})
        self.loaded = self.runtime.load_model("q4k-live")

    def _remove_registry(self):
        for suffix in ("", "-wal", "-shm", "-journal"):
            self.db_path.with_name(self.db_path.name + suffix).unlink(missing_ok=True)

    def _close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(10)
        self.assertFalse(self.thread.is_alive())
        self.runtime.unload_model("q4k-live")
        self.assertEqual(hashlib.sha256(FIXTURE.read_bytes()).hexdigest(), self.original_hash)
        self.assertEqual((FIXTURE.stat().st_size, FIXTURE.stat().st_mtime_ns), self.original_stat)
        self.assertEqual(sorted(path.name for path in FIXTURE.parent.iterdir()), self.original_files)

    def _post_json(self, path, body):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=30)
        try:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read()
            self.assertEqual(response.status, 200, data.decode())
            return json.loads(data)
        finally:
            connection.close()

    def _stream(self, path, body):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=30)
        events = []
        done = False
        try:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200, response.read().decode() if response.status != 200 else "")
            expected_type = "text/event-stream" if path.startswith("/v1") else "application/x-ndjson"
            self.assertIn(expected_type, response.getheader("Content-Type"))
            while line := response.readline():
                line = line.strip()
                if not line:
                    continue
                if path.startswith("/v1"):
                    self.assertTrue(line.startswith(b"data: "))
                    if line == b"data: [DONE]":
                        done = True
                        break
                    events.append(json.loads(line[6:]))
                else:
                    event = json.loads(line)
                    events.append(event)
                    if event["done"]:
                        done = True
                        break
            self.assertTrue(done, "real inference stream omitted its terminal event")
            return events
        finally:
            connection.close()

    def test_both_live_protocols_match_direct_quantized_generation(self):
        messages = [{"role": "user", "content": "Hello Q4_K"}]
        ids = self.loaded.tokenizer.encode_chat(messages)
        expected_ids = list(self.loaded.model.generate_stream(ids, max_tokens=8, temperature=0.0, top_p=1.0))
        self.assertEqual(len(expected_ids), 8)
        expected_text = self.loaded.tokenizer.decode_tokens(expected_ids)
        self.assertTrue(expected_text)
        openai = self._stream("/v1/chat/completions", {
            "model": "q4k-live", "messages": messages, "stream": True,
            "max_tokens": 8, "temperature": 0.0, "top_p": 1.0,
        })
        openai_chunks = [event["choices"][0]["delta"].get("content", "") for event in openai]
        self.assertEqual("".join(openai_chunks), expected_text)
        self.assertEqual(openai[-1]["choices"][0]["finish_reason"], "stop")
        ollama = self._stream("/api/chat", {
            "model": "q4k-live", "messages": messages, "stream": True,
            "options": {"num_predict": 8, "temperature": 0.0},
        })
        ollama_chunks = [event.get("message", {}).get("content", "") for event in ollama]
        self.assertEqual("".join(ollama_chunks), expected_text)
        self.assertTrue(ollama[-1]["done"])
        self.assertGreater(sum(bool(chunk) for chunk in openai_chunks), 1)
        self.assertGreater(sum(bool(chunk) for chunk in ollama_chunks), 1)
        self.assertEqual(self.runtime.active_requests, 0)
        self.assertEqual(self.runtime.total_tokens_generated, 16)
        self.assertEqual(Path(self.loaded.source_path).resolve(), FIXTURE.resolve())
        self.assertLess(self.db_path.stat().st_size, FIXTURE.stat().st_size)
        print("live Q4_K OpenAI/Ollama tokens:", expected_ids, "weight copies: 0")

    def test_q4k_fixture_matches_independent_numpy_oracle(self):
        reference = json.loads(REFERENCE.read_text())
        self.assertEqual(self.original_hash, reference["model_q4_k_gguf_sha256"])
        logits = self.loaded.model.forward(reference["prompt_ids"]).detach().cpu()
        torch.testing.assert_close(logits, torch.tensor(reference["logits"], dtype=logits.dtype),
                                   atol=1e-4, rtol=1e-4)
        tokens = list(self.loaded.model.generate_stream(reference["prompt_ids"], max_tokens=8, temperature=0.0, top_p=1.0))
        self.assertEqual(tokens, reference["expected_greedy_next_8"])
        print("Q4_K independent oracle greedy parity:", tokens)


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ServerGgufLiveTests))
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-430 PASS: real Q4_K unified-server OpenAI/Ollama streams, oracle parity and zero weight copies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
