"""Tests for the Pillar 3 scaffold -> build -> test -> mint smoke (WHISP2-115)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pillar3_smoke as P  # noqa: E402
import wh_scaffold as W  # noqa: E402
import agora_wh_runner as R  # noqa: E402


class SmokePipelineTests(unittest.TestCase):
    def test_full_pipeline_passes_and_mints(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            mint = Path(d) / "out" / "mint.json"
            report = P.run_smoke(d, "WHISP2-115-R2", mint_path=mint)
            self.assertTrue(report["passed"])
            self.assertEqual(report["token"], "WHISP2_115_R2_OK")
            self.assertEqual([s["step"] for s in report["steps"]], ["scaffold", "build", "test", "mint"])
            self.assertTrue(all(s["ok"] for s in report["steps"]))
            self.assertTrue(mint.is_file())
            saved = json.loads(mint.read_text(encoding="utf-8"))
            self.assertEqual(saved["suite_run_id"], report["suite_run_id"])

    def test_every_tests_wh_file_runs_natively_and_passes(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            report = P.run_smoke(d, "WHISP2-115-R2")
            tests = [r for r in report["results"] if r["deliverable"].endswith(".wh")]
            self.assertGreaterEqual(len(tests), 1)
            for r in tests:
                self.assertTrue(r["passed"], r)
                self.assertEqual(r["mode"], R.ADAPTER_MODE)
                self.assertIn("WHISP2_115_R2_OK", r["output"])

    def test_build_step_is_clean_on_a_fresh_scaffold(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            scaffold = W.scaffold_project(d, "WHISP2-115-R2")
            self.assertEqual(P.verify_build(scaffold), [])

    def test_build_step_flags_a_tampered_file(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            scaffold = W.scaffold_project(d, "WHISP2-115-R2")
            tampered = Path(scaffold.project_dir) / "src" / "main.wh"
            tampered.write_bytes(tampered.read_bytes() + b"\n# edited\n")
            self.assertEqual(P.verify_build(scaffold), ["src/main.wh"])

    def test_build_step_flags_a_deleted_file(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            scaffold = W.scaffold_project(d, "WHISP2-115-R2")
            Path(scaffold.project_dir, "README.md").unlink()
            self.assertEqual(P.verify_build(scaffold), ["README.md"])

    def test_failing_test_stops_pipeline_before_mint(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            mint = Path(d) / "mint.json"
            original_scaffold = W.scaffold_project

            def scaffold_then_break(parent, ticket, **kw):
                res = original_scaffold(parent, ticket, **kw)
                test = Path(res.project_dir, "tests", "test_whisp2_115_r2.wh")
                test.write_bytes(b"fn main():\n    assert(1 == 2)\n    return true\n")
                # keep the recorded hash honest so the build step passes and the test step is what fails
                for f in res.files:
                    if f["relative"] == "tests/test_whisp2_115_r2.wh":
                        f["sha256"] = P._sha_file(test)
                return res

            P.W.scaffold_project = scaffold_then_break
            try:
                with self.assertRaises(P.SmokeError):
                    P.run_smoke(d, "WHISP2-115-R2", mint_path=mint)
            finally:
                P.W.scaffold_project = original_scaffold
            self.assertFalse(mint.exists(), "no receipt may be minted when tests fail")

    def test_non_empty_target_is_refused_by_scaffold(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            P.run_smoke(d, "WHISP2-115-R2")
            with self.assertRaises(W.ScaffoldError):
                P.run_smoke(d, "WHISP2-115-R2")

    def test_bad_ticket_id_is_refused(self):
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            with self.assertRaises(W.ScaffoldError):
                P.run_smoke(d, "not a ticket!!")


class CliTests(unittest.TestCase):
    def test_main_prints_token_on_success(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = P.main(["WHISP2-115-R2", "--dir", d])
            self.assertEqual(rc, 0)
            self.assertIn("PILLAR3_SMOKE_OK", buf.getvalue())
            self.assertIn("step test: ok", buf.getvalue())

    def test_main_returns_nonzero_on_refused_target(self):
        import io
        import contextlib
        with tempfile.TemporaryDirectory(prefix="p3_") as d:
            P.main(["WHISP2-115-R2", "--dir", d])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = P.main(["WHISP2-115-R2", "--dir", d])
            self.assertEqual(rc, 1)
            self.assertIn("PILLAR3_SMOKE_FAIL", buf.getvalue())


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (SmokePipelineTests, CliTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("PILLAR3_SMOKE_TESTS_OK: scaffold/build/test/mint verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
