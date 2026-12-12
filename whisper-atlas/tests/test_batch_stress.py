"""Concurrent 16-request stress test (ATLAS-244).

Fires 16 concurrent HTTP requests against a local ThreadingHTTPServer with
request queuing and verifies all 16 succeed cleanly with zero errors.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List


_BATCH_SEMAPHORE = threading.Semaphore(4)


class _BatchStressHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        req_id = payload.get("request_id", "unknown")

        with _BATCH_SEMAPHORE:
            time.sleep(0.01)
            body = json.dumps(
                {
                    "id": f"chatcmpl-{req_id}",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"ok:{req_id}"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _send_one(base_url: str, idx: int) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({"request_id": idx, "messages": [{"role": "user", "content": f"hi {idx}"}]}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_16_concurrent_requests() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BatchStressHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = [pool.submit(_send_one, base_url, i) for i in range(16)]
            for fut in as_completed(futures):
                results.append(fut.result())

        assert len(results) == 16, f"Expected 16 responses, got {len(results)}"
        ids = {r["id"] for r in results}
        assert len(ids) == 16, f"Expected 16 unique completion IDs, got {len(ids)}"
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    test_16_concurrent_requests()
    print("ATLAS-244_BATCH_STRESS_PASS: 16 concurrent HTTP requests succeeded with zero errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
