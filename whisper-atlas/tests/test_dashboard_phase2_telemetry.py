import json
import subprocess
import sys
import threading
import unittest
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from atlas.kv.paged_allocator import PagedAllocator
from atlas.moe.telemetry import MoETelemetry
from test_moe_telemetry import TinyMoE

SCRIPT = ROOT / "dashboard" / "js" / "phase2_telemetry.js"


class ParsedPanel(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags = []
        self.text = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)

    def handle_data(self, text):
        self.text.append(text)

    def content(self):
        return " ".join(self.text)


class DashboardPhase2TelemetryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(427)
        self.telemetry = MoETelemetry()
        self.model = TinyMoE(self.telemetry)
        self.inputs = torch.randn(4, 8)
        self.allocator = PagedAllocator(4, 2)

    def _snapshot(self):
        used, free = self.allocator.leaked(), self.allocator.free_count()
        return {"moe": self.telemetry.snapshot(),
                "paged_kv": {"used_blocks": used, "total_blocks": used + free, "free_blocks": free}}

    def _node(self, flag, argument, check=True):
        result = subprocess.run(["node", str(SCRIPT), flag, argument],
                                capture_output=True, text=True, timeout=20)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        return result

    def test_real_sparse_observations_render_and_format(self):
        self.model(self.inputs)
        self.allocator.alloc("chat", 17)
        snapshot = self._snapshot()
        result = self._node("--json", json.dumps(snapshot))
        layer = snapshot["moe"]["layers"]["0"]
        expected_rate = f"{100 * layer['cache_hits'] / layer['cache_lookups']:.1f}%"
        self.assertEqual(result["data"]["layers"][0]["activeExperts"], "2.00")
        self.assertEqual(result["data"]["layers"][0]["cacheHitRate"], expected_rate)
        parsed = ParsedPanel(result["html"])
        self.assertIn("table", parsed.tags)
        self.assertIn("Active experts/token", parsed.content())
        self.assertIn(expected_rate, parsed.content())
        self.assertIn("2 / 6 (33.3%)", parsed.content())
        self.assertIn("not a physical VRAM measurement", parsed.content())

    def test_unobserved_is_unavailable_not_zero_and_layer_ids_are_escaped(self):
        result = self._node("--json", json.dumps(self._snapshot()))
        self.assertEqual(result["data"]["layers"][0]["activeExperts"], "Unavailable")
        self.assertEqual(result["data"]["layers"][0]["cacheHitRate"], "Unavailable")
        self.assertEqual(result["data"]["kv"]["usage"], "0.0%")
        empty = self._node("--json", "{}")
        self.assertIsNone(empty["data"]["kv"])
        snapshot = self._snapshot()
        snapshot["moe"]["layers"]["<img src=x onerror=alert(1)>"] = snapshot["moe"]["layers"].pop("0")
        parsed = ParsedPanel(self._node("--json", json.dumps(snapshot))["html"])
        self.assertNotIn("img", parsed.tags)
        self.assertIn("<img src=x onerror=alert(1)>", parsed.content())

    def test_live_http_updates_from_inference_and_shared_block_table(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/telemetry":
                    self.send_error(503, "telemetry unavailable")
                    return
                body = json.dumps(owner._snapshot()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            self.model(self.inputs)
            self.allocator.alloc("first", 17)
            self.allocator.share("first", "shared", 2)
            first = ParsedPanel(self._node("--fetch-json", url + "/telemetry")["html"])
            self.assertIn("2 / 6 (33.3%)", first.content())
            self.model(self.inputs)
            self.allocator.alloc("second", 16)
            second = ParsedPanel(self._node("--fetch-json", url + "/telemetry")["html"])
            self.assertIn("3 / 6 (50.0%)", second.content())
            self.assertNotEqual(first.content(), second.content())
            for sequence in ("first", "shared", "second"):
                self.allocator.free(sequence)
            final = ParsedPanel(self._node("--fetch-json", url + "/telemetry")["html"])
            self.assertIn("0 / 6 (0.0%)", final.content())
            error = self._node("--fetch-json", url + "/unavailable", check=False)
            self.assertNotEqual(error.returncode, 0)
            self.assertIn("HTTP 503", error.stderr)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_malformed_observations_fail_explicitly(self):
        for kv in ({"used_blocks": 3, "total_blocks": 2},
                   {"used_blocks": -1, "total_blocks": 6},
                   {"used_blocks": 1, "total_blocks": 6, "free_blocks": 6}):
            result = self._node("--json", json.dumps({"paged_kv": kv}), check=False)
            self.assertNotEqual(result.returncode, 0)
        snapshot = self._snapshot()
        snapshot["moe"]["layers"]["0"]["cache_hits"] = 1
        result = self._node("--json", json.dumps(snapshot), check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("inconsistent", result.stderr)


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DashboardPhase2TelemetryTests))
    if not result.wasSuccessful():
        return 1
    print("ATLAS-427 PASS: live Node HTTP telemetry renders real sparse inference and shared KV block usage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
