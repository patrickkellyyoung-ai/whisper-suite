"""End-to-end ATLAS adapter to executable code-patch qualification.

The test uses a real loopback HTTP socket implementing ATLAS's documented
OpenAI-compatible contract. This keeps CI offline while exercising the actual
HTTP adapter, response parsing, unified-diff parser, patch application, and
Python execution as one coding flow.
"""
from __future__ import annotations

import json
import sys
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage
from apex.coding.patch_engine import apply_hunks, parse_unified_diff
from apex.providers.atlas_adapter import AtlasAdapter


SOURCE_BEFORE = "def total(values):\n    subtotal = sum(values)\n    return subtotal - 1\n"
EXPECTED_PATCH = "\n".join((
    "--- a/src/calculator.py",
    "+++ b/src/calculator.py",
    "@@ -1,3 +1,3 @@",
    " def total(values):",
    "     subtotal = sum(values)",
    "-    return subtotal - 1",
    "+    return subtotal",
    "",
))


class AtlasCodingHandler(BaseHTTPRequestHandler):
    calls: list[tuple[str, str, dict | None, str | None]] = []

    def log_message(self, _format, *_args):
        pass

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        self.calls.append(("GET", self.path, None, self.headers.get("Authorization")))
        if self.path != "/v1/models":
            return self._send(404, {"error": "unknown route"})
        return self._send(200, {"object": "list", "data": [{"id": "atlas-coder-local"}]})

    def do_POST(self):  # noqa: N802
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size) or b"{}")
        self.calls.append(("POST", self.path, payload, self.headers.get("Authorization")))
        if self.path != "/v1/chat/completions":
            return self._send(404, {"error": "unknown route"})
        if payload.get("model") != "atlas-coder-local" or not payload.get("messages"):
            return self._send(400, {"error": "invalid coding request"})
        return self._send(200, {
            "id": "atlas-coding-e2e",
            "model": "atlas-coder-local",
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": EXPECTED_PATCH},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 21, "completion_tokens": 18},
        })


def exercise_atlas_to_patch_flow() -> dict:
    """Run a local ATLAS protocol exchange and apply its generated diff in memory."""
    AtlasCodingHandler.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), AtlasCodingHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        adapter = AtlasAdapter(f"http://127.0.0.1:{server.server_port}",
                               api_key="local-e2e-key", timeout_s=2)
        models = adapter.list_models()
        assert models[0]["id"] == "atlas-coder-local"
        answer = adapter.generate(
            "atlas-coder-local",
            [ChatMessage(role="user", content="Fix total so it returns the sum. Return a unified diff.")],
            temperature=0,
            max_tokens=128,
        )
        assert answer.provider == "atlas" and answer.finish_reason == "stop"
        assert answer.prompt_tokens == 21 and answer.completion_tokens == 18

        file_patches = parse_unified_diff(answer.content)
        assert len(file_patches) == 1
        file_patch = file_patches[0]
        assert file_patch.target == "src/calculator.py"
        before = SOURCE_BEFORE.splitlines()
        after, offsets = apply_hunks(before, file_patch.hunks, path=file_patch.target)
        patched_source = "\n".join(after) + "\n"
        assert offsets == [0]

        baseline: dict = {}
        exec(compile(SOURCE_BEFORE, "src/calculator.py", "exec"), baseline)
        patched: dict = {}
        exec(compile(patched_source, "src/calculator.py", "exec"), patched)
        assert baseline["total"]([2, 3, 5]) == 9, "the seeded source must exhibit the bug"
        assert patched["total"]([2, 3, 5]) == 10, "the ATLAS patch must correct the result"
        assert patched["total"]([]) == 0

        chat_calls = [call for call in AtlasCodingHandler.calls if call[0] == "POST"]
        assert len(chat_calls) == 1
        method, path, payload, auth = chat_calls[0]
        assert path == "/v1/chat/completions" and auth == "Bearer local-e2e-key"
        assert payload["messages"][0]["content"].startswith("Fix total")
        return {"model": models[0]["id"], "provider": answer.provider,
                "tokens": answer.prompt_tokens + answer.completion_tokens,
                "target": file_patch.target, "baseline": 9, "patched": 10,
                "requests": len(AtlasCodingHandler.calls)}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class TestAtlasCodingE2E(unittest.TestCase):
    def test_adapter_generated_patch_executes_correctly(self):
        evidence = exercise_atlas_to_patch_flow()
        self.assertEqual(evidence["provider"], "atlas")
        self.assertEqual(evidence["patched"], 10)
        self.assertEqual(evidence["requests"], 2)


def main() -> int:
    result = pytest.main(["-q", "-p", "no:cacheprovider", str(__import__("pathlib").Path(__file__).resolve())])
    if result == pytest.ExitCode.OK:
        print("APEX151_ATLAS_CODING_E2E_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
