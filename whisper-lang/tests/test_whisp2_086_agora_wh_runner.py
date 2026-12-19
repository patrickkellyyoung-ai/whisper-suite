"""Tests for the Agora native .wh test runner adapter (WHISP2-086)."""

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.swarm_sdk import agora_wh_runner as ar  # noqa: E402

GOOD_WH = '''# token: DEMO_086_OK
fn add(a: Int, b: Int) -> Int:
    return a + b

fn main():
    let r = add(2, 3)
    assert(r == 5)
    print("DEMO_086_OK")
    return true
'''

RET_TOKEN_WH = '''fn main():
    return "RET_TOKEN_OK"
'''

OTHER_TOKEN_WH = '''# token: OTHER_OK
fn main():
    print("OTHER_OK")
    return true
'''

FAIL_RETURN_WH = '''# token: FAIL_OK
fn main():
    print("FAIL_OK")
    return false
'''

SILENT_WH = '''fn main():
    let x = 1
'''

RAISING_WH = '''fn main():
    assert(false)
    return true
'''

TOP_LEVEL_WH = '''# token: TOP_OK
print("TOP_OK")
'''

ENV_WH = '''# token: ENV_OK
fn main():
    assert(expected == 7)
    print("ENV_OK")
    return true
'''


class RunnerResultTests(unittest.TestCase):
    def test_passing_program_payload_shape_and_digests(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.wh"
            p.write_text(GOOD_WH, encoding="utf-8")
            res = ar.run_wh_test(p)
            self.assertTrue(res.passed)
            self.assertEqual(res.token, "DEMO_086_OK")   # declared in comment
            self.assertTrue(res.token_present)
            self.assertEqual(res.returncode, 0)
            self.assertIsNone(res.error)
            self.assertIs(res.return_value, True)
            payload = res.to_smoke_payload()
            for key in ("run_id", "kind", "argv", "command", "cwd", "returncode",
                        "passed", "timed_out", "duration_s", "expect_token",
                        "token_present", "output", "output_sha256", "output_tail",
                        "deliverable", "deliverable_info", "created_at", "mode",
                        "error", "return_value"):
                self.assertIn(key, payload)
            self.assertEqual(payload["kind"], "wh-smoke")
            self.assertEqual(payload["mode"], "wh-native")
            self.assertTrue(payload["passed"])
            self.assertFalse(payload["timed_out"])
            self.assertRegex(payload["run_id"], r"^smoke-[0-9a-f]{12}$")
            self.assertIn("DEMO_086_OK", payload["output"])
            self.assertEqual(payload["output_sha256"],
                             hashlib.sha256(payload["output"].encode()).hexdigest())
            src_bytes = GOOD_WH.encode("utf-8")
            self.assertEqual(payload["deliverable_info"]["sha256"],
                             hashlib.sha256(src_bytes).hexdigest())
            self.assertEqual(payload["deliverable_info"]["size"], len(src_bytes))
            self.assertEqual(payload["deliverable_info"]["language"], "wh")
            self.assertEqual(payload["deliverable"], str(p.resolve()))
            self.assertGreaterEqual(res.duration_s, 0.0)
            self.assertTrue(res.created_at.endswith("Z"))

    def test_token_returned_as_string_counts_as_present(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ret.wh"
            p.write_text(RET_TOKEN_WH, encoding="utf-8")
            res = ar.run_wh_test(p, token="RET_TOKEN_OK")
            self.assertTrue(res.passed)
            self.assertTrue(res.token_present)
            self.assertEqual(res.return_value, "RET_TOKEN_OK")
            self.assertTrue(ar.run_wh_test(p, token="MISSING_OK").passed is False)

    def test_declared_token_variants_and_override(self):
        self.assertEqual(ar.declared_token("# token: A_B_OK\n"), "A_B_OK")
        self.assertEqual(ar.declared_token("// pass token = X_1_OK\n"), "X_1_OK")
        self.assertEqual(ar.declared_token("  # pass_token: Z_OK\n"), "Z_OK")
        self.assertIsNone(ar.declared_token("# token: not_a_token\n"))
        self.assertIsNone(ar.declared_token("fn main():\n    return true\n"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "other.wh"
            p.write_text(OTHER_TOKEN_WH, encoding="utf-8")
            self.assertTrue(ar.run_wh_test(p).passed)  # declared OTHER_OK
            override = ar.run_wh_test(p, token="DEMO_086_OK")
            self.assertFalse(override.passed)
            self.assertFalse(override.token_present)
            self.assertEqual(override.returncode, 1)

    def test_missing_token_in_output_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.wh"
            p.write_text(GOOD_WH, encoding="utf-8")
            res = ar.run_wh_test(p, token="EXPECTED_ELSEWHERE_OK")
            self.assertFalse(res.passed)
            self.assertFalse(res.token_present)
            self.assertEqual(res.returncode, 1)
            self.assertEqual(res.expect_token if hasattr(res, "expect_token")
                             else res.token, "EXPECTED_ELSEWHERE_OK")

    def test_raising_program_is_captured_as_failure(self):
        with tempfile.TemporaryDirectory() as td:
            for name, src in (("raise.wh", RAISING_WH),
                              ("undef.wh", "fn main():\n    let x = nope\n    return true\n")):
                p = Path(td) / name
                p.write_text(src, encoding="utf-8")
                res = ar.run_wh_test(p)
                self.assertFalse(res.passed, name)
                self.assertIsNotNone(res.error, name)
                self.assertEqual(res.returncode, 1, name)
                payload = res.to_smoke_payload()
                self.assertFalse(payload["passed"])
                self.assertTrue(payload["error"])

    def test_return_false_fails_even_when_token_printed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "failret.wh"
            p.write_text(FAIL_RETURN_WH, encoding="utf-8")
            res = ar.run_wh_test(p)
            self.assertFalse(res.passed)
            self.assertTrue(res.token_present)
            self.assertIs(res.return_value, False)
            self.assertEqual(res.returncode, 1)

    def test_silent_none_program_without_token_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "silent.wh"
            p.write_text(SILENT_WH, encoding="utf-8")
            res = ar.run_wh_test(p)
            self.assertFalse(res.passed)
            self.assertTrue(res.token_present)   # no token expected
            self.assertEqual(res.returncode, 1)

    def test_top_level_script_without_main_passes_with_token(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "top.wh"
            p.write_text(TOP_LEVEL_WH, encoding="utf-8")
            res = ar.run_wh_test(p)
            self.assertTrue(res.passed)
            self.assertIsNone(res.return_value)
            self.assertIn("TOP_OK", res.output)

    def test_extra_env_is_passed_into_program(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "env.wh"
            p.write_text(ENV_WH, encoding="utf-8")
            self.assertTrue(ar.run_wh_test(p, extra_env={"expected": 7}).passed)
            bad = ar.run_wh_test(p, extra_env={"expected": 8})
            self.assertFalse(bad.passed)
            self.assertIsNotNone(bad.error)

    def test_run_id_deterministic_and_overridable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.wh"
            p.write_text(GOOD_WH, encoding="utf-8")
            a = ar.run_wh_test(p)
            b = ar.run_wh_test(p)
            self.assertEqual(a.run_id, b.run_id)
            c = ar.run_wh_test(p, token="DIFFERENT_OK")
            self.assertNotEqual(a.run_id, c.run_id)
            custom = ar.run_wh_test(p, run_id="smoke-custom123")
            self.assertEqual(custom.run_id, "smoke-custom123")
            with self.assertRaises(ar.WhRunnerError):
                ar.run_wh_test(p, run_id="bad id!")
            with self.assertRaises(ar.WhRunnerError):
                ar.run_wh_test(p, run_id="x")

    def test_missing_and_empty_files_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ar.WhRunnerError):
                ar.run_wh_test(Path(td) / "missing.wh")
            empty = Path(td) / "empty.wh"
            empty.write_text("   \n# only a comment\n", encoding="utf-8")
            with self.assertRaises(ar.WhRunnerError):
                ar.run_wh_test(empty)

    def test_receipt_helpers_match_finish_ticket_structures(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.wh"
            p.write_text(GOOD_WH, encoding="utf-8")
            res = ar.run_wh_test(p)
            entry = res.to_receipt_entry()
            self.assertEqual(entry["ok"], True)
            self.assertIn(str(p.resolve()), entry["cmd"])
            self.assertIn("DEMO_086_OK", entry["output_tail"])
            self.assertEqual(entry["run_id"], res.run_id)
            files = res.to_receipt_files()
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0]["path"], str(p.resolve()))
            self.assertEqual(files[0]["sha256"],
                             hashlib.sha256(GOOD_WH.encode()).hexdigest())
            # Structures must survive JSON encoding for finish_ticket receipts.
            json.dumps({"files": files, "tests": [entry]})

    def test_json_and_dict_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.wh"
            p.write_text(GOOD_WH, encoding="utf-8")
            res = ar.run_wh_test(p)
            data = res.as_dict()
            self.assertEqual(data["passed"], True)
            self.assertEqual(data["mode"], "wh-native")
            self.assertEqual(json.loads(res.to_json())["run_id"], res.run_id)
            out = Path(td) / "payload.json"
            written = ar.write_payload(res.to_smoke_payload(), out)
            self.assertEqual(written, out)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(loaded["passed"])
            self.assertEqual(loaded["expect_token"], "DEMO_086_OK")


class SuiteAndCliTests(unittest.TestCase):
    def _files(self, td):
        good = Path(td) / "good.wh"
        good.write_text(GOOD_WH, encoding="utf-8")
        bad = Path(td) / "bad.wh"
        bad.write_text(OTHER_TOKEN_WH, encoding="utf-8")
        return good, bad

    def test_suite_aggregates_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as td:
            good, bad = self._files(td)
            suite = ar.run_wh_suite([good, bad], token="DEMO_086_OK")
            self.assertFalse(suite["passed"])
            self.assertEqual(suite["total"], 2)
            self.assertEqual(suite["passed_count"], 1)
            self.assertEqual(suite["failed_count"], 1)
            self.assertTrue(suite["suite_run_id"].startswith("wh-suite-"))
            self.assertEqual(len(suite["results"]), 2)
            self.assertTrue(suite["results"][0]["passed"])
            self.assertFalse(suite["results"][1]["passed"])
            summary = ar.format_summary(suite)
            self.assertIn("1/2 passed", summary)
            self.assertIn("PASS", summary)
            self.assertIn("FAIL", summary)

    def test_suite_fail_fast_stops_after_first_failure(self):
        with tempfile.TemporaryDirectory() as td:
            good, bad = self._files(td)
            suite = ar.run_wh_suite([bad, good], token="DEMO_086_OK", fail_fast=True)
            self.assertEqual(suite["total"], 1)
            self.assertEqual(len(suite["results"]), 1)
            self.assertFalse(suite["passed"])
            with self.assertRaises(ar.WhRunnerError):
                ar.run_wh_suite([])

    def test_cli_single_file_pass_json_and_out(self):
        with tempfile.TemporaryDirectory() as td:
            good, bad = self._files(td)
            out = Path(td) / "out.json"
            buf = StringIO()
            with redirect_stdout(buf):
                rc = ar.main(["--json", "--out", str(out), str(good)])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["passed"])
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["run_id"],
                             payload["run_id"])

            buf = StringIO()
            with redirect_stdout(buf):
                rc = ar.main([str(bad), "--token", "DEMO_086_OK"])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL", buf.getvalue())

    def test_cli_multi_file_summary_and_fail_fast(self):
        with tempfile.TemporaryDirectory() as td:
            good, bad = self._files(td)
            buf = StringIO()
            with redirect_stdout(buf):
                rc = ar.main([str(good), str(bad), "--token", "DEMO_086_OK"])
            self.assertEqual(rc, 1)
            self.assertIn("1/2 passed", buf.getvalue())
            buf = StringIO()
            with redirect_stdout(buf):
                rc = ar.main(["--json", "--fail-fast", "--token", "DEMO_086_OK",
                              str(bad), str(good)])
            self.assertEqual(rc, 1)
            suite = json.loads(buf.getvalue())
            self.assertEqual(suite["total"], 1)

    def test_cli_missing_file_returns_two(self):
        with tempfile.TemporaryDirectory() as td:
            err = StringIO()
            with redirect_stderr(err):
                rc = ar.main([str(Path(td) / "nope.wh")])
            self.assertEqual(rc, 2)
            self.assertIn("not found", err.getvalue())

    def test_module_token(self):
        self.assertEqual(ar.PASS_TOKEN, "WHISP2_086_OK")


if __name__ == "__main__":
    unittest.main()
