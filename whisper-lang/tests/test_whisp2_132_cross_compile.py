"""Tests for whisper_lang/ecosystem/test_cross_compile.py (WHISP2-132-R2).

Runs the real matrix and checks that: win-x64 and wasm32 both run and match the
Python reference on every case; linux-x64 is never reported as ran on a host that
cannot execute it; a wrong result is reported as failed for WebAssembly; a missing
rustup is reported as failed rather than passed; installed-target parsing is used
for the Linux decision; and the reference agrees with the expected semantics
(truncating division, division by zero gives 0).

Run:  python -I tests\\test_whisp2_132_cross_compile.py   (prints WHISP2-132-R2 PASS)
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

import test_cross_compile as cc  # noqa: E402
import wh_c_abi as abi  # noqa: E402
import wh_web_runner as wr  # noqa: E402


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cls.matrix = cc.run_matrix(Path(tmp) / "out")

    def test_windows_target_ran_against_the_reference(self):
        if not sys.platform.startswith("win"):
            self.skipTest("win-x64 needs a Windows host")
        self.assertEqual(self.matrix["win-x64"]["status"], "ran", self.matrix["win-x64"])

    def test_wasm_target_ran_against_the_reference(self):
        self.assertEqual(self.matrix["wasm32"]["status"], "ran", self.matrix["wasm32"])

    def test_linux_is_never_reported_as_ran_on_this_host(self):
        self.assertIn(self.matrix["linux-x64"]["status"],
                      {"not_installed", "built_not_run", "failed"})
        self.assertNotEqual(self.matrix["linux-x64"]["status"], "ran")

    def test_every_target_has_a_status_and_detail(self):
        for target in cc.TARGETS:
            self.assertIn("status", self.matrix[target])
            self.assertTrue(self.matrix[target]["detail"])


class FailureDetectionTests(unittest.TestCase):
    def test_wrong_wasm_result_is_reported_as_failed(self):
        exports = abi.parse_exports(cc.EXPORT_SOURCE)
        with mock.patch.object(wr, "node_run", return_value=["999"] * len(cc.CASES)):
            result = cc.build_wasm32(exports)
        self.assertEqual(result["status"], "failed")
        self.assertIn("want", result["detail"])

    def test_wasm_runtime_error_is_reported_as_failed(self):
        exports = abi.parse_exports(cc.EXPORT_SOURCE)
        with mock.patch.object(wr, "node_run", side_effect=wr.WasmError("node missing")):
            result = cc.build_wasm32(exports)
        self.assertEqual(result, {"status": "failed", "detail": "node missing"})

    def test_missing_rustup_is_failed_not_passed(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with mock.patch.object(cc, "_installed_rust_targets", return_value=None):
                result = cc.build_linux_x64(Path(tmp))
        self.assertEqual(result["status"], "failed")

    def test_linux_not_installed_names_the_install_command(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with mock.patch.object(cc, "_installed_rust_targets", return_value={"x86_64-pc-windows-msvc"}):
                result = cc.build_linux_x64(Path(tmp))
        self.assertEqual(result["status"], "not_installed")
        self.assertIn(f"rustup target add {cc.LINUX_TARGET}", result["detail"])


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.exports = abi.parse_exports(cc.EXPORT_SOURCE)

    def test_reference_uses_truncating_division_and_zero_guard(self):
        self.assertEqual(cc._reference(self.exports, "quotient", [-7, 2]), "-3")
        self.assertEqual(cc._reference(self.exports, "quotient", [7, 0]), "0")
        self.assertEqual(cc._reference(self.exports, "remainder", [-7, 2]), "-1")
        self.assertEqual(cc._reference(self.exports, "remainder", [9, 0]), "0")

    def test_reference_add_matches_the_source_expression(self):
        self.assertEqual(cc._reference(self.exports, "add", [3, 4]), "11")

    def test_every_case_names_a_declared_export(self):
        names = {e.name for e in self.exports}
        for name, args in cc.CASES:
            self.assertIn(name, names)
            self.assertEqual(len(args), 2)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-132-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
