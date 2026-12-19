from __future__ import annotations

import sys
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.cutover.win_packager import PackageError, audit_wheel, build_release, launcher_text


class WindowsPackagerTests(unittest.TestCase):
    def test_builds_and_audits_real_wheel_and_launcher(self):
        release = build_release(ROOT / "dist" / "windows")
        wheel = Path(release["wheel"])
        launcher = Path(release["launcher"])
        self.assertTrue(release["ok"])
        self.assertTrue(wheel.is_file())
        self.assertTrue(launcher.is_file())
        audit = audit_wheel(wheel)
        self.assertGreater(audit["files"], 100)
        self.assertTrue(audit["has_atlas_cli"])
        with zipfile.ZipFile(wheel) as archive:
            metadata = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            self.assertNotIn(b"llama", archive.read(metadata).lower())
            self.assertIn("atlas/__main__.py", archive.namelist())

    def test_launcher_uses_module_entrypoint_and_forwards_arguments(self):
        text = launcher_text()
        self.assertIn('"%ATLAS_PYTHON%" -m atlas %*', text)
        self.assertIn(".venv\\Scripts\\python.exe", text)
        self.assertIn("exit /b %ERRORLEVEL%", text)

    def test_audit_rejects_non_wheel(self):
        with self.assertRaises(PackageError):
            audit_wheel(ROOT / "README.md")


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(WindowsPackagerTests))
    print("ATLAS3-188-R2_OK")
    if not result.wasSuccessful():
        raise SystemExit(1)
