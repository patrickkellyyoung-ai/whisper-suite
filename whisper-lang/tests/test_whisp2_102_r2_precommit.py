"""Tests for the Swarm CI pre-commit hook (WHISP2-102-R2).

Covers: file collection (dirs, exclusions, missing/oversized/non-.wh),
format stage (check vs --fix), lint stage (hard vs soft), test stage
(injected executor + the real CLI executor end-to-end on a temp .wh
file), and CLI exit codes/JSON output.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.swarm_sdk import wh_precommit as pc  # noqa: E402

CLEAN_WH = """fn main():
    print("hello")
"""

UNFORMATTED_WH = """fn main():
      print("hello")   
"""

LINTY_WH = """fn main():
    let unused_thing = 1
    print("hi")
"""

PASSING_TEST_WH = """fn test_ok():
    assert 1 + 1 == 2

fn main():
    test_ok()
"""

FAILING_TEST_WH = """fn test_bad():
    assert 1 + 1 == 3

fn main():
    test_bad()
"""


def _write(tmp: Path, name: str, text: str) -> Path:
    path = tmp / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class CollectTests(unittest.TestCase):
    def test_collects_dirs_filters_and_reports_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            good = _write(tmp_p, "src/a.wh", CLEAN_WH)
            _write(tmp_p, "src/vendor/skip.wh", CLEAN_WH)
            _write(tmp_p, "src/b.txt", "not whisper")
            big = _write(tmp_p, "src/big.wh", "x" * 100)
            files, problems = pc.collect_wh_files(
                [tmp_p / "src", tmp_p / "missing_dir", tmp_p / "src" / "b.txt"],
                pc.HookConfig(max_file_bytes=50))
            self.assertIn(good, files)
            self.assertNotIn(big, files)
            self.assertTrue(any("missing path" in p for p in problems))
            self.assertTrue(any("oversized" in p for p in problems))
            self.assertTrue(any("not a .wh file" in p for p in problems))
            self.assertFalse(any("vendor" in str(f) for f in files))

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            pc.HookConfig(style="fancy")
        with self.assertRaises(ValueError):
            pc.HookConfig(max_file_bytes=0)
        with self.assertRaises(ValueError):
            pc.HookConfig(test_timeout_s=0)


class FormatStageTests(unittest.TestCase):
    def test_check_mode_fails_unformatted(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            clean = _write(tmp_p, "clean.wh", CLEAN_WH)
            messy = _write(tmp_p, "messy.wh", UNFORMATTED_WH)
            stage = pc.run_format_stage([clean, messy], pc.HookConfig())
            self.assertFalse(stage.ok)
            bad = [f for f in stage.findings if not f.ok]
            self.assertEqual([f.file for f in bad], [str(messy)])
            self.assertEqual(messy.read_text(encoding="utf-8"), UNFORMATTED_WH)  # untouched

    def test_fix_mode_rewrites_and_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            messy = _write(tmp_p, "messy.wh", UNFORMATTED_WH)
            stage = pc.run_format_stage([messy], pc.HookConfig(fix_format=True))
            self.assertTrue(stage.ok)
            fixed = messy.read_text(encoding="utf-8")
            self.assertNotEqual(fixed, UNFORMATTED_WH)
            self.assertTrue(fixed.endswith("\n"))
            # idempotent: a second check pass is clean
            self.assertTrue(pc.run_format_stage([messy], pc.HookConfig()).ok)


class LintStageTests(unittest.TestCase):
    def test_hard_and_soft_lint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            linty = _write(tmp_p, "linty.wh", LINTY_WH)
            hard = pc.run_lint_stage([linty], pc.HookConfig())
            self.assertFalse(hard.ok)
            self.assertTrue(all(not f.ok for f in hard.findings if f.code))
            soft = pc.run_lint_stage([linty], pc.HookConfig(fail_on_lint_warnings=False))
            self.assertTrue(soft.ok)


class TestStageTests(unittest.TestCase):
    def _executor(self, verdicts):
        def run(path, tests):
            return {t.name: verdicts.get(t.name, (False, "unknown")) for t in tests}
        return run

    def test_injected_executor_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            passing = _write(tmp_p, "pass.wh", PASSING_TEST_WH)
            failing = _write(tmp_p, "fail.wh", FAILING_TEST_WH)
            stage = pc.run_test_stage(
                [passing, failing], pc.HookConfig(),
                executor=self._executor({"test_ok": (True, "assert held"),
                                         "test_bad": (False, "assertion failed")}))
            self.assertFalse(stage.ok)
            bad = [f for f in stage.findings if not f.ok]
            self.assertEqual(len(bad), 1)
            self.assertIn("test_bad", bad[0].message)

    def test_test_stage_skipped_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = _write(Path(tmp), "x.wh", PASSING_TEST_WH)
            stage = pc.run_test_stage([f], pc.HookConfig(run_tests=False))
            self.assertTrue(stage.skipped)
            self.assertTrue(stage.ok)

    def test_real_cli_executor_end_to_end(self):
        """The default executor shells out to the real CLI test runner."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            passing = _write(tmp_p, "real_pass.wh", PASSING_TEST_WH)
            failing = _write(tmp_p, "real_fail.wh", FAILING_TEST_WH)
            stage = pc.run_test_stage([passing, failing], pc.HookConfig())
            by_file = {(f.file, f.message.split(":")[0]): f.ok for f in stage.findings}
            self.assertTrue(by_file.get((str(passing), "test_ok"), False))
            self.assertFalse(by_file.get((str(failing), "test_bad"), True))
            self.assertFalse(stage.ok)


class ReportAndCliTests(unittest.TestCase):
    def test_run_precommit_ok_and_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            clean = _write(tmp_p, "clean.wh", CLEAN_WH)
            report = pc.run_precommit([clean], pc.HookConfig(run_tests=False))
            self.assertTrue(report.ok, report.render())
            self.assertEqual([s.name for s in report.stages], ["fmt", "lint", "test"])
            self.assertTrue(report.stages[-1].skipped)  # tests disabled -> skipped, not failed
            empty = pc.run_precommit([tmp_p / "nothing_here"], pc.HookConfig())
            self.assertFalse(empty.ok)
            self.assertTrue(any("missing path" in p for p in empty.problems))

    def test_unknown_stage_rejected(self):
        with self.assertRaises(ValueError):
            pc.run_precommit(["."], stages=("fmt", "nope"))

    def test_cli_exit_codes_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            clean = _write(tmp_p, "clean.wh", CLEAN_WH)
            buf = StringIO()
            with redirect_stdout(buf):
                code = pc.main([str(clean), "--no-tests", "--json"])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["ok"])
            self.assertEqual([s["name"] for s in data["stages"]], ["fmt", "lint", "test"])
            self.assertTrue(data["stages"][-1]["skipped"])
            self.assertEqual(data["stages"][0]["findings"][0]["message"], "formatted")

            messy = _write(tmp_p, "messy.wh", UNFORMATTED_WH)
            with redirect_stdout(StringIO()):
                self.assertEqual(pc.main([str(messy), "--no-tests"]), 1)
                self.assertEqual(pc.main([str(messy), "--no-tests", "--fix"]), 0)

    def test_module_runs_as_script(self):
        """`python -m whisper_lang.swarm_sdk.wh_precommit` works like the CLI."""
        proc = subprocess.run(
            [sys.executable, "-m", "whisper_lang.swarm_sdk.wh_precommit", "--help"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        self.assertIn("pre-commit", proc.stdout)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    if result.result.wasSuccessful():
        print("WHISP2-102-R2_OK: pre-commit hook runs whfmt, whlint and wh test with real gates")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
