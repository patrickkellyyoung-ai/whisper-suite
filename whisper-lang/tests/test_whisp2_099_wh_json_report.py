"""Tests for structured JSON Agora report formatting (WHISP2-099)."""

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

from whisper_lang.swarm_sdk import wh_json_report as jr  # noqa: E402

PYTEST_OUTPUT = """============================= test session starts =============================
tests/test_math.py::test_add PASSED [ 25%]
tests/test_math.py::test_sub PASSED [ 50%]
tests/test_math.py::test_mul FAILED [ 75%]
tests/test_math.py::test_skip SKIPPED (slow) [100%]
FAILED tests/test_math.py::test_mul - assert 1 == 2
========================= 2 passed, 1 failed, 1 skipped in 0.10s ===============
"""

UNITTEST_OUTPUT = """test_add (tests.test_mod.TestMath) ... ok
test_bad (tests.test_mod.TestMath) ... FAIL
test_err (tests.test_mod.TestMath) ... ERROR
test_slow (tests.test_mod.TestMath) ... skipped 'later'
"""


def raw_smoke(**overrides):
    raw = {
        "run_id": "smoke-0123456789ab",
        "kind": "smoke",
        "passed": True,
        "returncode": 0,
        "timed_out": False,
        "duration_s": 0.25,
        "expect_token": "DEMO_OK",
        "token_present": True,
        "output": PYTEST_OUTPUT,
        "deliverable": "C:/proj/demo.py",
        "deliverable_info": {"path": "C:/proj/demo.py", "sha256": "a" * 64,
                             "size": 123},
        "created_at": "2026-12-17 01:00:00",
    }
    raw.update(overrides)
    return raw


class ParserTests(unittest.TestCase):
    def test_parse_pytest_output(self):
        recs = jr.parse_pytest_output(PYTEST_OUTPUT)
        self.assertEqual([r["name"] for r in recs], [
            "tests/test_math.py::test_add",
            "tests/test_math.py::test_sub",
            "tests/test_math.py::test_mul",
            "tests/test_math.py::test_skip",
        ])
        self.assertEqual([r["status"] for r in recs],
                         ["passed", "passed", "failed", "skipped"])
        self.assertEqual([r["ok"] for r in recs], [True, True, False, False])
        self.assertEqual([r["skipped"] for r in recs], [False, False, False, True])
        # Short summary line deduplicates existing verbose entry.
        self.assertEqual(len(recs), 4)

    def test_parse_pytest_output_short_only_lines(self):
        text = "FAILED tests/a.py::test_x - boom\nERROR tests/a.py::test_y\n"
        recs = jr.parse_pytest_output(text)
        self.assertEqual([(r["name"], r["status"]) for r in recs],
                         [("tests/a.py::test_x", "failed"),
                          ("tests/a.py::test_y", "error")])

    def test_parse_unittest_output(self):
        recs = jr.parse_unittest_output(UNITTEST_OUTPUT)
        self.assertEqual([r["status"] for r in recs],
                         ["passed", "failed", "error", "skipped"])
        self.assertEqual(recs[0]["name"], "tests.test_mod.TestMath.test_add")
        self.assertEqual([r["ok"] for r in recs], [True, False, False, False])

    def test_parse_test_output_auto_detects_and_rejects_bad_input(self):
        combined = PYTEST_OUTPUT + "\n" + UNITTEST_OUTPUT
        recs = jr.parse_test_output(combined)
        self.assertEqual(len(recs), 8)
        self.assertEqual(jr.parse_test_output("random text\n"), [])
        with self.assertRaises(jr.JsonReportError):
            jr.parse_pytest_output(None)
        with self.assertRaises(jr.JsonReportError):
            jr.parse_unittest_output(123)

    def test_summarize_tests(self):
        tests = jr.parse_test_output(PYTEST_OUTPUT)
        summary = jr.summarize_tests(tests)
        self.assertEqual(summary, {"total": 4, "passed": 2, "failed": 1,
                                   "skipped": 1, "errored": 0})


class SmokeReportTests(unittest.TestCase):
    def test_build_smoke_report_canonical_shape(self):
        rep = jr.build_smoke_report(raw_smoke(), ticket="WHISP2-099-R2", agent="Fred")
        self.assertEqual(rep["schema"], jr.SCHEMA_VERSION)
        self.assertEqual(rep["kind"], "smoke")
        self.assertEqual(rep["ticket"], "WHISP2-099-R2")
        self.assertEqual(rep["agent"], "Fred")
        self.assertEqual(rep["run_id"], "smoke-0123456789ab")
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["status"], "pass")
        self.assertTrue(rep["token_present"])
        self.assertEqual(rep["expect_token"], "DEMO_OK")
        self.assertEqual(rep["deliverable"]["path"], "C:/proj/demo.py")
        self.assertEqual(rep["deliverable"]["sha256"], "a" * 64)
        self.assertEqual(rep["deliverable"]["size"], 123)
        self.assertEqual(rep["summary"], {"total": 4, "passed": 2, "failed": 1,
                                          "skipped": 1, "errored": 0})
        self.assertEqual(len(rep["tests"]), 4)
        self.assertEqual(rep["output"]["sha256"],
                         hashlib.sha256(PYTEST_OUTPUT.encode()).hexdigest())
        self.assertEqual(rep["output"]["lines"], len(PYTEST_OUTPUT.splitlines()))
        self.assertIn("FAILED", rep["output"]["tail"])
        self.assertEqual(jr.validate_report(rep), [])
        json.dumps(rep)

    def test_smoke_failure_status_and_short_output_tail(self):
        raw = raw_smoke(passed=False, returncode=1, timed_out=True,
                        token_present=False, output="short output",
                        output_tail="custom tail", output_sha256="b" * 64)
        rep = jr.build_smoke_report(raw)
        self.assertEqual(rep["status"], "fail")
        self.assertFalse(rep["passed"])
        self.assertTrue(rep["timed_out"])
        self.assertEqual(rep["returncode"], 1)
        self.assertEqual(rep["output"]["tail"], "custom tail")
        self.assertEqual(rep["output"]["sha256"], "b" * 64)
        self.assertIsNone(rep["ticket"])
        self.assertEqual(rep["tests"], [])
        self.assertEqual(rep["summary"]["total"], 0)

    def test_smoke_missing_deliverable_info_defaults(self):
        raw = raw_smoke()
        raw.pop("deliverable_info")
        rep = jr.build_smoke_report(raw)
        self.assertIsNone(rep["deliverable"]["sha256"])
        self.assertIsNone(rep["deliverable"]["size"])
        self.assertEqual(rep["tests"][0]["status"], "passed")   # wait: prefix differs

    def test_smoke_input_validation(self):
        with self.assertRaises(jr.JsonReportError):
            jr.build_smoke_report("not a mapping")
        bads = [
            raw_smoke(run_id=""), raw_smoke(passed="yes"), raw_smoke(deliverable=""),
            raw_smoke(returncode="0"), raw_smoke(duration_s=-1),
            raw_smoke(output=123), raw_smoke(expect_token=7),
        ]
        for bad in bads:
            with self.assertRaises(jr.JsonReportError):
                jr.build_smoke_report(bad)


class MintAndCheckTests(unittest.TestCase):
    def test_build_mint_report_computes_file_digest(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "deliverable.py"
            content = "print('hi')\n"
            f.write_bytes(content.encode())
            rep = jr.build_mint_report("WHISP2-099-R2", "smoke-abc123", str(f),
                                       passed=True, sealed=True, agent="Fred",
                                       signature="sig", receipt="receipt.json",
                                       tests=jr.parse_test_output(PYTEST_OUTPUT))
            self.assertEqual(rep["kind"], "mint")
            self.assertEqual(rep["status"], "pass")
            self.assertEqual(rep["deliverable"]["sha256"],
                             hashlib.sha256(content.encode()).hexdigest())
            self.assertEqual(rep["deliverable"]["size"], len(content.encode()))
            self.assertEqual(rep["summary"]["total"], 4)
            self.assertEqual(jr.validate_report(rep), [])

    def test_mint_failure_and_validation_edges(self):
        rep_fail = jr.build_mint_report("T-1", "r1", "C:/nope.py",
                                        sha256="c" * 64, passed=True, sealed=False)
        self.assertEqual(rep_fail["status"], "fail")
        self.assertFalse(rep_fail["sealed"])
        rep_fail2 = jr.build_mint_report("T-1", "r1", "C:/nope.py",
                                         sha256="c" * 64, passed=False, sealed=True)
        self.assertEqual(rep_fail2["status"], "fail")
        with self.assertRaises(jr.JsonReportError):
            jr.build_mint_report("T-1", "r1", "C:/nope.py", passed=True, sealed=True)
        with self.assertRaises(jr.JsonReportError):
            jr.build_mint_report("T-1", "r1", "C:/nope.py", sha256="xyz",
                                 passed=True, sealed=True)
        for kwargs in ({"ticket": ""}, {"run_id": ""}, {"deliverable": ""},
                       {"passed": 1}, {"sealed": "yes"}):
            base = dict(ticket="T-1", run_id="r1", deliverable="C:/x.py",
                        sha256="d" * 64, passed=True, sealed=True)
            base.update(kwargs)
            with self.assertRaises(jr.JsonReportError):
                jr.build_mint_report(base.pop("ticket"), base.pop("run_id"),
                                     base.pop("deliverable"), **base)

    def test_build_check_report_allowed_and_denied(self):
        ok = jr.build_check_report("WHISP2-099-R2", allowed=True, mode="enforce",
                                   reason="valid sealed receipt",
                                   receipt="receipt.json",
                                   token={"ok": True, "note": "verified"})
        self.assertEqual(ok["kind"], "check")
        self.assertEqual(ok["status"], "allowed")
        self.assertTrue(ok["allowed"])
        self.assertEqual(ok["token"], {"ok": True, "note": "verified"})
        self.assertEqual(jr.validate_report(ok), [])
        denied = jr.build_check_report("WHISP2-099-R2", allowed=False, mode="enforce",
                                       reason="invalid receipt", token=False)
        self.assertEqual(denied["status"], "denied")
        self.assertEqual(denied["token"], {"ok": False, "note": ""})
        self.assertTrue(jr.build_check_report("T-1", allowed=True, mode="warn",
                                              reason="ok", token=True)["token"]["ok"])

    def test_check_input_validation(self):
        with self.assertRaises(jr.JsonReportError):
            jr.build_check_report("", allowed=True, mode="enforce", reason="x")
        with self.assertRaises(jr.JsonReportError):
            jr.build_check_report("T", allowed="yes", mode="enforce", reason="x")
        with self.assertRaises(jr.JsonReportError):
            jr.build_check_report("T", allowed=True, mode="", reason="x")
        with self.assertRaises(jr.JsonReportError):
            jr.build_check_report("T", allowed=True, mode="enforce", reason=5)
        with self.assertRaises(jr.JsonReportError):
            jr.build_check_report("T", allowed=True, mode="enforce", reason="x",
                                  token="yes")
        with self.assertRaises(jr.JsonReportError):
            jr.build_check_report("T", allowed=True, mode="enforce", reason="x",
                                  token={"ok": "nope", "note": ""})
        with self.assertRaises(jr.JsonReportError):
            jr.build_check_report("T", allowed=True, mode="enforce", reason="x",
                                  receipt=12)


class ValidationTests(unittest.TestCase):
    def test_validate_report_rejects_bad_top_level(self):
        self.assertEqual(jr.validate_report("nope"), ["report must be an object"])
        self.assertTrue(jr.validate_report({})) 
        rep = jr.build_smoke_report(raw_smoke())
        bad_schema = dict(rep, schema="wrong")
        self.assertTrue(any("schema" in e for e in jr.validate_report(bad_schema)))
        bad_kind = dict(rep, kind="weird")
        self.assertTrue(any("kind" in e for e in jr.validate_report(bad_kind)))

    def test_validate_report_catches_tampered_smoke(self):
        rep = jr.build_smoke_report(raw_smoke())
        tampered = dict(rep, status="fail")
        self.assertTrue(any("status" in e for e in jr.validate_report(tampered)))
        tampered = dict(rep, summary={"total": 99, "passed": 0, "failed": 0,
                                      "skipped": 0, "errored": 0})
        self.assertTrue(any("summary" in e for e in jr.validate_report(tampered)))
        bad_tests = json.loads(json.dumps(rep))
        bad_tests["tests"][0]["ok"] = False  # status says passed
        self.assertTrue(any("inconsistent" in e for e in jr.validate_report(bad_tests)))
        bad_deliv = json.loads(json.dumps(rep))
        bad_deliv["deliverable"]["sha256"] = "XYZ"
        self.assertTrue(any("sha256" in e for e in jr.validate_report(bad_deliv)))
        bad_out = json.loads(json.dumps(rep))
        bad_out["output"]["tail"] = 5
        self.assertTrue(any("output.tail" in e for e in jr.validate_report(bad_out)))
        bad_dur = json.loads(json.dumps(rep))
        bad_dur["duration_s"] = -3
        self.assertTrue(any("duration_s" in e for e in jr.validate_report(bad_dur)))

    def test_validate_report_catches_tampered_mint_and_check(self):
        mint = jr.build_mint_report("T-1", "r1", "C:/x.py", sha256="e" * 64,
                                    passed=True, sealed=True)
        tampered = dict(mint, status="fail")
        self.assertTrue(any("status" in e for e in jr.validate_report(tampered)))
        tampered = json.loads(json.dumps(mint))
        tampered["deliverable"]["sha256"] = None
        self.assertTrue(any("sha256" in e for e in jr.validate_report(tampered)))
        chk = jr.build_check_report("T-1", allowed=True, mode="enforce", reason="ok")
        tampered = dict(chk, status="denied")
        self.assertTrue(any("status" in e for e in jr.validate_report(tampered)))
        tampered = json.loads(json.dumps(chk))
        tampered["token"] = {"ok": "x", "note": ""}
        self.assertTrue(any("token" in e for e in jr.validate_report(tampered)))
        tampered = json.loads(json.dumps(chk))
        tampered["mode"] = ""
        self.assertTrue(any("mode" in e for e in jr.validate_report(tampered)))


class ChainTests(unittest.TestCase):
    def _reports(self):
        smoke = jr.build_smoke_report(raw_smoke(), ticket="WHISP2-099-R2")
        mint = jr.build_mint_report("WHISP2-099-R2", "smoke-0123456789ab",
                                    "C:/proj/demo.py", sha256="f" * 64,
                                    passed=True, sealed=True)
        check = jr.build_check_report("WHISP2-099-R2", allowed=True, mode="enforce",
                                      reason="valid sealed receipt",
                                      run_id="smoke-0123456789ab")
        return smoke, mint, check

    def test_merge_chain_ok_for_consistent_stages(self):
        smoke, mint, check = self._reports()
        chain = jr.merge_chain(smoke, mint, check)
        self.assertEqual(chain["schema"], jr.CHAIN_SCHEMA)
        self.assertTrue(chain["ok"])
        self.assertEqual(chain["mismatches"], [])
        self.assertEqual(chain["ticket"], "WHISP2-099-R2")
        self.assertEqual(chain["run_id"], "smoke-0123456789ab")
        self.assertEqual(set(chain["stages"]), {"smoke", "mint", "check"})
        json.dumps(chain)

    def test_merge_chain_detects_ticket_and_run_id_mismatches(self):
        smoke, mint, check = self._reports()
        mint_wrong = dict(mint, ticket="OTHER-1")
        chain = jr.merge_chain(smoke, mint_wrong, check)
        self.assertFalse(chain["ok"])
        self.assertTrue(any("ticket mismatch" in m for m in chain["mismatches"]))
        mint_rid = dict(mint, run_id="smoke-ffffffffffff")
        chain = jr.merge_chain(smoke, mint_rid, check)
        self.assertFalse(chain["ok"])
        self.assertTrue(any("run_id mismatch" in m for m in chain["mismatches"]))
        check_rid = dict(check, run_id="smoke-000000000000")
        chain = jr.merge_chain(smoke, mint, check_rid)
        self.assertTrue(any("run_id mismatch" in m for m in chain["mismatches"]))

    def test_merge_chain_detects_failed_stages_and_invalid_reports(self):
        smoke, mint, check = self._reports()
        failing_smoke = dict(smoke, passed=False, status="fail")
        chain = jr.merge_chain(failing_smoke, mint, check)
        self.assertFalse(chain["ok"])
        self.assertTrue(any("smoke" in m and "did not pass" in m
                            for m in chain["mismatches"]))
        unsealed = dict(mint, sealed=False, status="fail")
        chain = jr.merge_chain(smoke, unsealed, check)
        self.assertTrue(any("mint" in m and "not passed and sealed" in m
                            for m in chain["mismatches"]))
        denied = dict(check, allowed=False, status="denied")
        chain = jr.merge_chain(smoke, mint, denied)
        self.assertTrue(any("check" in m and "not allowed" in m
                            for m in chain["mismatches"]))
        broken = dict(smoke, schema="wrong")
        chain = jr.merge_chain(broken, mint, check)
        self.assertFalse(chain["ok"])
        self.assertTrue(any(m.startswith("smoke: schema") for m in chain["mismatches"]))

    def test_json_serialization_helpers(self):
        smoke, _, _ = self._reports()
        text = jr.to_json(smoke)
        self.assertEqual(json.loads(text)["run_id"], smoke["run_id"])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            written = jr.write_report(smoke, out)
            self.assertEqual(written, out)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), smoke)


class CliTests(unittest.TestCase):
    def test_cli_smoke_from_runner_json(self):
        with tempfile.TemporaryDirectory() as td:
            raw_file = Path(td) / "raw.json"
            raw_file.write_text(json.dumps(raw_smoke()), encoding="utf-8")
            out = Path(td) / "canonical.json"
            buf = StringIO()
            with redirect_stdout(buf):
                rc = jr.main(["smoke", str(raw_file), "--ticket", "WHISP2-099-R2",
                              "--agent", "Fred", "--out", str(out)])
            self.assertEqual(rc, 0)
            report = json.loads(buf.getvalue())
            self.assertEqual(report["kind"], "smoke")
            self.assertEqual(report["ticket"], "WHISP2-099-R2")
            self.assertEqual(report["agent"], "Fred")
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), report)
            self.assertEqual(jr.validate_report(report), [])

    def test_cli_chain_and_mismatch_exit_code(self):
        smoke, mint, check = ChainTests()._reports()
        with tempfile.TemporaryDirectory() as td:
            files = []
            for name, rep in (("s.json", smoke), ("m.json", mint), ("c.json", check)):
                p = Path(td) / name
                p.write_text(json.dumps(rep), encoding="utf-8")
                files.append(str(p))
            buf = StringIO()
            with redirect_stdout(buf):
                rc = jr.main(["chain", *files])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

            bad_mint = dict(mint, ticket="OTHER-9")
            bad_file = Path(td) / "bad_mint.json"
            bad_file.write_text(json.dumps(bad_mint), encoding="utf-8")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = jr.main(["chain", files[0], str(bad_file), files[2]])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(buf.getvalue())["ok"])

    def test_cli_error_cases(self):
        with tempfile.TemporaryDirectory() as td:
            err = StringIO()
            with redirect_stderr(err):
                rc = jr.main(["smoke", str(Path(td) / "missing.json")])
            self.assertEqual(rc, 2)
            bad = Path(td) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = jr.main(["smoke", str(bad)])
            self.assertEqual(rc, 2)
            # Missing required smoke keys -> validation error.
            incomplete = Path(td) / "incomplete.json"
            incomplete.write_text(json.dumps({"passed": True}), encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = jr.main(["smoke", str(incomplete)])
            self.assertEqual(rc, 2)
            self.assertIn("run_id", err.getvalue())
            # chain with wrong file count.
            valid = Path(td) / "v.json"
            valid.write_text(json.dumps(jr.build_smoke_report(raw_smoke())),
                             encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = jr.main(["chain", str(valid)])
            self.assertEqual(rc, 2)

    def test_module_token(self):
        self.assertEqual(jr.PASS_TOKEN, "WHISP2_099_OK")


if __name__ == "__main__":
    unittest.main()
