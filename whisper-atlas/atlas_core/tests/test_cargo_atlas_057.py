"""ATLAS-057 acceptance: release build produces a loadable atlas_core DLL.

Runs the real `scripts/build_atlas_core.py` (cargo build --release, copy to
atlas/_native/, ctypes load) and asserts the artifact is present, non-empty,
and loads cleanly.

    python test_cargo_atlas_057.py   ->  ATLAS_057_BUILD PASS
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "scripts" / "build_atlas_core.py"
NATIVE = ROOT / "atlas" / "_native"
ARTIFACT = NATIVE / ("atlas_core.dll" if sys.platform.startswith("win") else
                     "libatlas_core.dylib" if sys.platform == "darwin" else
                     "libatlas_core.so")


class TestCargoAtlas057(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        proc = subprocess.run([sys.executable, str(SCRIPT)], cwd=str(ROOT),
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=900)
        cls.out = proc.stdout + proc.stderr
        cls.rc = proc.returncode

    def test_build_script_exit_zero(self):
        self.assertEqual(self.rc, 0, msg=self.out[-3000:])

    def test_artifact_exists_and_nonempty(self):
        self.assertTrue(ARTIFACT.is_file(), msg=str(ARTIFACT))
        self.assertGreater(ARTIFACT.stat().st_size, 0)

    def test_artifact_loads_via_ctypes(self):
        import ctypes
        lib = ctypes.CDLL(str(ARTIFACT))
        self.assertIsNotNone(lib)

    def test_success_marker_printed(self):
        self.assertIn("ATLAS_057_BUILD OK", self.out, msg=self.out[-2000:])


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 3 and not result.skipped:
        print("ATLAS_057_BUILD PASS")
        sys.exit(0)
    sys.exit(1)
