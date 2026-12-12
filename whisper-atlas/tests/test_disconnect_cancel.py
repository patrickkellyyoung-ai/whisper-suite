"""ATLAS-243: disconnect a real HTTP stream running the golden CUDA model."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from atlas.api.openai_http import create_openai_server
from atlas.backends.torch_cuda_model import TorchCudaModel
from atlas.batch.kv_slots import KVSlotManager
from atlas.sources.factory import open_tensor_source


class DisconnectCancellationTest(unittest.TestCase):
    def test_disconnect_releases_request_and_slot_then_reuses(self):
        if not torch.cuda.is_available():
            self.skipTest("real CUDA golden model is required")
        source = open_tensor_source(ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors")
        model = TorchCudaModel.from_source(source, device="cuda:0")
        slots = KVSlotManager(1)
        finished = threading.Event()
        produced = []
        serial = 0

        def generate(prompt, params):
            nonlocal serial
            serial += 1
            request_id = f"disconnect-{serial}"
            assignment = slots.acquire(request_id)
            if assignment is None:
                raise RuntimeError("previous HTTP request leaked the only KV slot")
            ids = list(prompt.encode("utf-8"))
            count = 0
            try:
                for _ in range(int(params["max_tokens"])):
                    next_id = int(torch.argmax(model.forward(ids)[-1]).item())
                    ids.append(next_id)
                    count += 1
                    yield f"<{next_id}>"
                    time.sleep(0.01)
            finally:
                slots.release(request_id)
                produced.append(count)
                finished.set()

        server = create_openai_server(model_provider=[{"id": "golden"}], generate_fn=generate)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True,
        )
        thread.start()
        try:
            for cycle in range(3):
                finished.clear()
                connection = http.client.HTTPConnection(*server.server_address, timeout=10)
                response = None
                try:
                    connection.request(
                        "POST", "/v1/chat/completions",
                        json.dumps({"model": "golden", "messages": [
                            {"role": "user", "content": f"cancel {cycle}"},
                        ], "stream": True, "max_tokens": 64}),
                        {"Content-Type": "application/json"},
                    )
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    while True:
                        line = response.readline()
                        self.assertTrue(line, "stream ended before its first model token")
                        if line.startswith(b"data: "):
                            event = json.loads(line[6:])
                            if event["choices"][0]["delta"].get("content"):
                                break
                    self.assertEqual(len(slots.active()), 1)
                    self.assertEqual(server.active_requests, 1)
                    response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
                finally:
                    if response is not None:
                        response.close()
                    connection.close()
                self.assertTrue(finished.wait(10), "generation never released after disconnect")
                deadline = time.monotonic() + 5
                while server.active_requests and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(server.active_requests, 0)
                self.assertEqual(slots.active(), ())
                self.assertLess(produced[-1], 64)
                self.assertGreater(produced[-1], 0)
                print(f"disconnect cycle={cycle}: generated={produced[-1]} active_requests=0 slot=free")
            finished.clear()
            connection = http.client.HTTPConnection(*server.server_address, timeout=10)
            try:
                connection.request(
                    "POST", "/v1/chat/completions",
                    json.dumps({"model": "golden", "messages": [
                        {"role": "user", "content": "slot reused"},
                    ], "stream": True, "max_tokens": 4}),
                    {"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(b"data: [DONE]", response.read())
                response.close()
            finally:
                connection.close()
            self.assertTrue(finished.wait(5))
            self.assertEqual(produced[-1], 4)
            self.assertEqual(slots.active(), ())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
            del model
            source.close()
            torch.cuda.empty_cache()
        self.assertFalse(thread.is_alive())


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DisconnectCancellationTest)
    )
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-243 PASS: real HTTP disconnect cancels golden-model inference and releases/reuses slot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
