"""Test suite for the live .wh playground compile/run API (WHISP2-112-R2).

Exercises wh_playground.py end to end over real HTTP: a successful run, a program
that fails to compile, a program that exits with an error, a runaway program
stopped by the timeout, an oversized body, malformed bodies, and the page and
health routes. Each test checks a specific response field, not just the status code.

Run:  python -I whisper_lang\\swarm_sdk\\test_wh_playground.py   (prints WHISP2-112-R2 PASS)
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wh_playground as pg  # noqa: E402

JSON_HEADERS = {"Content-Type": "application/json"}
HELLO = 'fn main() -> i32:\n    print("hello from the playground")\n    return 0\n'


class RunApiTests(unittest.TestCase):
    """Calls run_source directly, so each field is checked without HTTP in the way."""

    def test_successful_program_reports_stdout_and_zero_exit(self):
        result = pg.run_source(HELLO)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("hello from the playground", result["stdout"])
        self.assertFalse(result["timed_out"])
        self.assertFalse(result["truncated"])
        self.assertIsNone(result["error"])

    def test_failing_assertion_reports_nonzero_exit_and_error_text(self):
        result = pg.run_source("fn main() -> i32:\n    assert 1 == 2\n    return 0\n")
        self.assertFalse(result["ok"])
        self.assertNotEqual(result["exit_code"], 0)
        self.assertEqual(result["error"], "program exited with an error")
        self.assertFalse(result["timed_out"])

    def test_syntax_error_is_a_failed_run_not_an_exception(self):
        result = pg.run_source("fn main( -> i32:\n    return 0\n")
        self.assertFalse(result["ok"])
        self.assertIsNotNone(result["exit_code"])
        self.assertNotEqual(result["exit_code"], 0)
        self.assertEqual(result["error"], "program exited with an error")

    def test_runaway_program_is_stopped_and_flagged(self):
        result = pg.run_source("fn main() -> i32:\n    while 1 == 1:\n        let spin = 1\n    return 0\n",
                               timeout=2.0)
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["ok"])
        self.assertIsNone(result["exit_code"])
        self.assertIn("stopped after 2.0 seconds", result["error"])

    def test_source_over_the_size_limit_never_runs(self):
        result = pg.run_source("#" * (pg.MAX_SOURCE_BYTES + 1))
        self.assertFalse(result["ok"])
        self.assertIsNone(result["exit_code"])
        self.assertEqual(result["error"], "source is too large")

    def test_non_text_source_is_rejected(self):
        result = pg.run_source(["not", "text"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "source must be text")


class HttpApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = pg.make_server(port=0, timeout=2.0)
        pg.serve_in_thread(cls.server)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def run_post(self, payload):
        raw = json.dumps(payload).encode("utf-8") if not isinstance(payload, bytes) else payload
        status, body = pg._request(self.base + "/run", raw, "POST", JSON_HEADERS)
        return status, json.loads(body)

    def test_compile_run_through_the_api_returns_program_output(self):
        status, body = self.run_post({"source": HELLO})
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertIn("hello from the playground", body["stdout"])

    def test_api_reports_program_failure_without_an_http_error(self):
        status, body = self.run_post({"source": "fn main() -> i32:\n    assert 1 == 2\n    return 0\n"})
        self.assertEqual(status, 200)
        self.assertFalse(body["ok"])

    def test_api_reports_timeout_for_runaway_program(self):
        status, body = self.run_post({"source": "fn main() -> i32:\n    while 1 == 1:\n        let s = 1\n    return 0\n"})
        self.assertEqual(status, 200)
        self.assertTrue(body["timed_out"])

    def test_oversized_request_gets_413(self):
        status, body = pg._request(self.base + "/run", b"x" * (pg.MAX_SOURCE_BYTES + 2048), "POST", JSON_HEADERS)
        self.assertEqual(status, 413)
        self.assertIn("too large", json.loads(body)["error"])

    def test_malformed_body_gets_400(self):
        status, body = pg._request(self.base + "/run", b"{not json", "POST", JSON_HEADERS)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"], "body must be JSON")

    def test_source_field_must_be_a_string(self):
        status, body = pg._request(self.base + "/run", b'{"source": 7}', "POST", JSON_HEADERS)
        self.assertEqual(status, 400)
        self.assertIn("source string", json.loads(body)["error"])

    def test_page_and_health_routes_answer(self):
        status, body = pg._request(self.base + "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")
        status, body = pg._request(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Whisper Lang local playground", body)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-112-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
