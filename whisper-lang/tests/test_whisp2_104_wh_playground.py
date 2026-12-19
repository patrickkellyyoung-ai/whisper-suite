"""Tests for whisper_lang/swarm_sdk/wh_playground.py (WHISP2-104-R2).

Starts the local playground on an ephemeral 127.0.0.1 port and exercises each
route and each safety limit over real HTTP: the page, health, a live program run,
runaway-program timeout, size limits, missing and malformed bodies, wrong methods,
unknown routes, error exit codes, output truncation, and refusal of non-local
bind addresses.

Run:  python -I tests\\test_whisp2_104_wh_playground.py   (prints WHISP2-104-R2 PASS)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "whisper_lang" / "swarm_sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

import wh_playground as pg  # noqa: E402

JSON_HEADERS = {"Content-Type": "application/json"}


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = pg.make_server(port=0, timeout=3.0)
        pg.serve_in_thread(cls.server)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def post_json(self, payload):
        return pg._request(self.base + "/run", json.dumps(payload).encode("utf-8"), "POST", JSON_HEADERS)

    def test_health_and_page(self):
        status, body = pg._request(self.base + "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok"})
        status, body = pg._request(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Whisper Lang local playground", body)
        self.assertIn(b"fetch(\"/run\"", body)

    def test_live_run_returns_stdout_and_success(self):
        status, body = self.post_json({"source": "fn main() -> i32:\n    print(\"sum \" + \"ok\")\n    return 0\n"})
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertTrue(result["ok"])
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("sum ok", result["stdout"])
        self.assertFalse(result["timed_out"])

    def test_failing_assertion_reports_error_exit(self):
        status, body = self.post_json({"source": "fn main() -> i32:\n    assert 1 == 2\n    return 0\n"})
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertFalse(result["ok"])
        self.assertNotEqual(result["exit_code"], 0)
        self.assertEqual(result["error"], "program exited with an error")

    def test_runaway_program_is_stopped_by_timeout(self):
        source = "fn main() -> i32:\n    while 1 == 1:\n        let spin = 1\n    return 0\n"
        status, body = self.post_json({"source": source})
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["ok"])
        self.assertIn("stopped after", result["error"])

    def test_oversized_body_is_refused_with_413(self):
        big = b"x" * (pg.MAX_SOURCE_BYTES + 2048)
        status, body = pg._request(self.base + "/run", big, "POST", JSON_HEADERS)
        self.assertEqual(status, 413)
        self.assertIn("too large", json.loads(body)["error"])

    def test_missing_content_length_is_refused(self):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        conn.putrequest("POST", "/run", skip_accept_encoding=True)
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        resp = conn.getresponse()
        self.assertEqual(resp.status, 411)
        conn.close()

    def test_malformed_json_and_wrong_shapes_are_400(self):
        status, _ = pg._request(self.base + "/run", b"{not json", "POST", JSON_HEADERS)
        self.assertEqual(status, 400)
        status, _ = pg._request(self.base + "/run", b"[1, 2]", "POST", JSON_HEADERS)
        self.assertEqual(status, 400)
        status, _ = pg._request(self.base + "/run", b"{\"source\": 3}", "POST", JSON_HEADERS)
        self.assertEqual(status, 400)

    def test_wrong_method_and_unknown_route(self):
        status, _ = pg._request(self.base + "/run")
        self.assertEqual(status, 405)
        status, _ = pg._request(self.base + "/nope")
        self.assertEqual(status, 404)
        status, _ = pg._request(self.base + "/nope", b"{}", "POST", JSON_HEADERS)
        self.assertEqual(status, 404)


class RunSourceTests(unittest.TestCase):
    def test_non_text_source_is_an_error_result(self):
        result = pg.run_source(42)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "source must be text")

    def test_oversized_source_is_refused_before_running(self):
        result = pg.run_source("#" * (pg.MAX_SOURCE_BYTES + 1))
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "source is too large")

    def test_output_is_capped(self):
        text, truncated = pg._cap("a" * (pg.MAX_OUTPUT_BYTES + 10))
        self.assertTrue(truncated)
        self.assertTrue(text.endswith("[output truncated]"))
        small, not_truncated = pg._cap("short")
        self.assertEqual(small, "short")
        self.assertFalse(not_truncated)


class SafetyTests(unittest.TestCase):
    def test_non_local_bind_address_is_refused(self):
        for host in ("0.0.0.0", "192.168.1.10", "example.com", "::"):
            with self.assertRaises(pg.PlaygroundError, msg=host):
                pg.make_server(host=host, port=0)

    def test_local_bind_addresses_are_accepted(self):
        for host in ("127.0.0.1", "localhost"):
            server = pg.make_server(host=host, port=0)
            server.server_close()


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-104-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
