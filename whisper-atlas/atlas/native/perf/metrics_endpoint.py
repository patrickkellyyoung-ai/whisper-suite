"""Publish live unified ATLAS telemetry as JSON or Prometheus text."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ROUTE = "/v1/atlas/metrics"
JSON = "application/json; charset=utf-8"
PROMETHEUS = "text/plain; version=0.0.4; charset=utf-8"
STATS = (
    ("atlas_active_requests", "gauge", "active_requests", "Active inference requests."),
    ("atlas_requests_total", "counter", "total_requests", "Inference requests started."),
    ("atlas_generated_units_total", "counter", "total_tokens_generated", "Generated tokens or chunks, depending on backend."),
    ("atlas_last_generated_units_per_second", "gauge", "last_tokens_per_sec", "Rate for the last measured generation."),
    ("atlas_uptime_seconds", "gauge", "uptime_s", "Runtime uptime in seconds."),
)
GPU_STATS = (
    ("atlas_gpu_memory_total_bytes", "total_vram_mb", "Device memory capacity."),
    ("atlas_gpu_memory_free_bytes", "free_vram_mb", "Free device memory."),
    ("atlas_gpu_memory_used_bytes", "used_vram_mb", "Used device memory."),
)


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def render_metrics(snapshot: dict, format_name: str) -> tuple[str, bytes]:
    if format_name == "json":
        return JSON, json.dumps(snapshot, allow_nan=False).encode("utf-8")
    if format_name != "prometheus":
        raise ValueError("format must be json or prometheus")
    lines = []
    for metric, kind, key, description in STATS:
        lines.extend((f"# HELP {metric} {description}", f"# TYPE {metric} {kind}",
                      f"{metric} {snapshot[key]}"))
    for metric, key, description in GPU_STATS:
        lines.extend((f"# HELP {metric} {description}", f"# TYPE {metric} gauge"))
        for gpu in snapshot["gpus"]:
            device = _label(gpu["device"])
            lines.append(f'{metric}{{device="{device}"}} {round(gpu[key] * 1048576)}')
    return PROMETHEUS, ("\n".join(lines) + "\n").encode("utf-8")


class EndpointTests(unittest.TestCase):
    def test_prometheus_units_and_escaped_label(self):
        snapshot = {
            "active_requests": 2, "total_requests": 13, "total_tokens_generated": 150,
            "last_tokens_per_sec": 12.5, "uptime_s": 1.1,
            "gpus": [{"device": 'test"\n\\', "total_vram_mb": 10, "free_vram_mb": 2.5, "used_vram_mb": 7.5}],
        }
        content_type, payload = render_metrics(snapshot, "prometheus")
        self.assertEqual(content_type, PROMETHEUS)
        self.assertIn(b"# TYPE atlas_requests_total counter\natlas_requests_total 13\n", payload)
        self.assertIn(b'free_bytes{device="test\\"\\n\\\\"} 2621440\n', payload)
        self.assertEqual(json.loads(render_metrics(snapshot, "json")[1]), snapshot)

    def test_live_unified_server_exposes_both_formats_and_rejects_bad_query(self):
        from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer

        opener = build_opener(ProxyHandler({}))
        with tempfile.TemporaryDirectory() as work:
            runtime = AtlasRuntimeManager(db_path=Path(work) / "atlas.sqlite")
            with UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard") as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}{ROUTE}"
                    with opener.open(url, timeout=10) as response:
                        self.assertEqual(response.headers.get_content_type(), "application/json")
                        snapshot = json.load(response)
                    self.assertEqual(snapshot["active_requests"], 0)
                    self.assertGreaterEqual(snapshot["uptime_s"], 0)
                    with opener.open(url + "?format=prometheus", timeout=10) as response:
                        self.assertEqual(response.headers.get_content_type(), "text/plain")
                        self.assertIn(b"atlas_active_requests 0\n", response.read())
                    with self.assertRaises(HTTPError) as error:
                        opener.open(url + "?format=prometheus&format=json", timeout=5)
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
                finally:
                    server.shutdown()
                    thread.join(timeout=5)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EndpointTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_143_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
