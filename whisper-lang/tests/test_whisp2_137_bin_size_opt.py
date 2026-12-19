"""Tests for whisper_lang/ecosystem/bin_size_opt.py (WHISP2-137-R2).

Uses real rustc builds. Covers: real library files produced per profile with the
reported size equal to the file size; startup measured in fresh processes; a profile
rustc rejects recorded as a failed variant with rustc's message; an unknown profile
refused; a build that is not correct never chosen even when smallest; the startup
budget filtering; the smallest correct build chosen; and an error when nothing
qualifies, rather than a silent choice.

Run:  python -I tests\\test_whisp2_137_bin_size_opt.py   (prints WHISP2-137-R2 PASS)
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ECO = ROOT / "whisper_lang" / "ecosystem"
SDK = ROOT / "whisper_lang" / "swarm_sdk"
for path in (ECO, SDK):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import bin_size_opt as bso  # noqa: E402
import wh_c_abi as abi  # noqa: E402

SOURCE = bso.EXPORT_SOURCE


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bso_"))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_build_produces_a_real_library_that_matches_the_reference(self):
        lib = bso.build_profile(SOURCE, "o2", self.tmp)
        self.assertTrue(lib.exists())
        self.assertGreater(lib.stat().st_size, 0)
        ok, detail = bso.check_correct(lib, abi.parse_exports(SOURCE))
        self.assertTrue(ok, detail)

    def test_unknown_profile_is_refused(self):
        with self.assertRaises(bso.OptimizerError):
            bso.build_profile(SOURCE, "nope", self.tmp)

    def test_rejected_profile_is_recorded_as_failed_with_rustc_message(self):
        with mock.patch.dict(bso.PROFILES, {"broken": ["-C", "opt-level=zz"]}):
            report = bso.survey(SOURCE, self.tmp, profiles=["broken"])
        variant = report.variants[0]
        self.assertFalse(variant.correct)
        self.assertIsNone(variant.library)
        self.assertIn("rustc rejected profile broken", variant.detail)


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bso_survey_"))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reported_size_equals_the_file_size_and_startup_is_measured(self):
        report = bso.survey(SOURCE, self.tmp, profiles=["o2"])
        variant = report.variants[0]
        self.assertTrue(variant.correct, variant.detail)
        self.assertEqual(variant.size_bytes, variant.library.stat().st_size)
        self.assertGreater(variant.startup_ms, 0.0)

    def test_startup_probe_is_a_fresh_process_timing(self):
        lib = bso.build_profile(SOURCE, "o2", self.tmp)
        ms = bso.measure_startup(lib, "add")
        self.assertGreater(ms, 0.0)
        self.assertLess(ms, 60_000.0)


class SelectionTests(unittest.TestCase):
    """Uses synthetic variants so the choice logic is tested independently of timings."""

    def fake_survey(self, specs):
        def fake(source, outdir, profiles=None):
            report = bso.Report()
            for name, size, startup, correct in specs:
                lib = outdir / f"{name}.so"
                report.variants.append(bso.Variant(profile=name, library=lib, size_bytes=size,
                                                   startup_ms=startup, correct=correct,
                                                   detail="ok" if correct else "wrong answer"))
            return report
        return fake

    def test_smallest_correct_build_is_chosen(self):
        specs = [("a", 900, 5.0, True), ("b", 400, 5.0, True), ("c", 200, 5.0, False)]
        with mock.patch.object(bso, "survey", side_effect=self.fake_survey(specs)):
            report = bso.optimize(SOURCE, Path(tempfile.gettempdir()))
        self.assertEqual(report.chosen.profile, "b")

    def test_incorrect_build_is_never_chosen_even_if_smallest(self):
        specs = [("small_wrong", 10, 1.0, False), ("right", 500, 1.0, True)]
        with mock.patch.object(bso, "survey", side_effect=self.fake_survey(specs)):
            report = bso.optimize(SOURCE, Path(tempfile.gettempdir()))
        self.assertEqual(report.chosen.profile, "right")

    def test_startup_budget_excludes_slow_builds(self):
        specs = [("tiny_slow", 100, 90.0, True), ("bigger_fast", 300, 10.0, True)]
        with mock.patch.object(bso, "survey", side_effect=self.fake_survey(specs)):
            report = bso.optimize(SOURCE, Path(tempfile.gettempdir()), startup_budget_ms=50.0)
        self.assertEqual(report.chosen.profile, "bigger_fast")

    def test_no_qualifying_build_raises_instead_of_choosing(self):
        specs = [("only", 300, 10.0, True)]
        with mock.patch.object(bso, "survey", side_effect=self.fake_survey(specs)):
            with self.assertRaises(bso.OptimizerError):
                bso.optimize(SOURCE, Path(tempfile.gettempdir()), startup_budget_ms=1.0)

    def test_no_correct_build_at_all_raises(self):
        specs = [("wrong", 100, 1.0, False)]
        with mock.patch.object(bso, "survey", side_effect=self.fake_survey(specs)):
            with self.assertRaises(bso.OptimizerError):
                bso.optimize(SOURCE, Path(tempfile.gettempdir()))


class CorrectnessGuardTests(unittest.TestCase):
    def test_a_wrong_library_is_reported_not_correct(self):
        tmp = Path(tempfile.mkdtemp(prefix="bso_guard_"))
        try:
            lib = bso.build_profile(SOURCE, "o2", tmp)
            wrong = SOURCE.replace("a + b * 2", "a + b * 3")
            ok, detail = bso.check_correct(lib, abi.parse_exports(wrong))
            self.assertFalse(ok)
            self.assertIn("want", detail)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-137-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
