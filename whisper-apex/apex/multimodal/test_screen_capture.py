"""Tests for apex/multimodal/screen_capture.py (APEX2-096-R2).

Run:  python -I apex\\multimodal\\test_screen_capture.py   (prints APEX2-096-R2 PASS)
Includes one real screen capture when PowerShell and a desktop session are available.
"""

from __future__ import annotations

import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.multimodal import screen_capture as sc  # noqa: E402


def make_png(width: int, height: int) -> bytes:
    """A valid solid-colour PNG of the given size."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x80\x40\x20" * width for _ in range(height))
    return sc.PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class RegionValidationTests(unittest.TestCase):
    def test_valid_region_inside_screen(self):
        self.assertEqual(sc.validate_region(0, 0, 1920, 1080, 1920, 1080), sc.Region(0, 0, 1920, 1080))

    def test_non_integer_coordinates_rejected(self):
        for bad in (1.5, "10", True, None):
            with self.assertRaises(sc.CaptureError, msg=repr(bad)):
                sc.validate_region(bad, 0, 10, 10, 1920, 1080)

    def test_non_positive_size_rejected(self):
        for w, h in ((0, 10), (10, 0), (-5, 10)):
            with self.assertRaises(sc.CaptureError):
                sc.validate_region(0, 0, w, h, 1920, 1080)

    def test_negative_origin_rejected(self):
        with self.assertRaises(sc.CaptureError):
            sc.validate_region(-1, 0, 10, 10, 1920, 1080)

    def test_region_past_screen_edge_rejected(self):
        with self.assertRaises(sc.CaptureError):
            sc.validate_region(1900, 0, 100, 10, 1920, 1080)
        with self.assertRaises(sc.CaptureError):
            sc.validate_region(0, 1070, 10, 20, 1920, 1080)

    def test_oversized_region_rejected(self):
        with self.assertRaises(sc.CaptureError):
            sc.validate_region(0, 0, sc.MAX_EDGE + 1, 10, 100000, 100000)
        with self.assertRaises(sc.CaptureError):
            sc.validate_region(0, 0, 7000, 7000, 10000, 10000)  # 49M pixels > cap


class ScriptTests(unittest.TestCase):
    def test_script_contains_only_validated_integers(self):
        script = sc._region_script(sc.Region(5, 6, 70, 80), "C:\\out\\shot.png")
        self.assertIn("CopyFromScreen(5, 6, 0, 0", script)
        self.assertIn("New-Object System.Drawing.Bitmap(70, 80)", script)

    def test_output_path_quotes_are_escaped(self):
        script = sc._region_script(sc.Region(0, 0, 1, 1), "C:\\it's\\x.png")
        self.assertIn("'C:\\it''s\\x.png'", script)


class CaptureWithInjectedRunnerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def writer(self, width, height, payload=None):
        def run(script: str) -> int:
            target = script.split("Save('", 1)[1].split("',", 1)[0].replace("''", "'")
            Path(target).write_bytes(payload if payload is not None else make_png(width, height))
            return 0
        return run

    def test_successful_capture_reports_dimensions_and_size(self):
        out = self.dir / "shot.png"
        res = sc.capture_region(sc.Region(0, 0, 32, 16), str(out), runner=self.writer(32, 16))
        self.assertEqual((res.width, res.height), (32, 16))
        self.assertEqual(res.size_bytes, out.stat().st_size)
        self.assertTrue(sc.is_png(res.path))

    def test_dimension_mismatch_is_rejected(self):
        with self.assertRaises(sc.CaptureError) as ctx:
            sc.capture_region(sc.Region(0, 0, 32, 16), str(self.dir / "a.png"), runner=self.writer(10, 10))
        self.assertIn("expected 32x16", str(ctx.exception))

    def test_non_png_output_is_rejected(self):
        with self.assertRaises(sc.CaptureError):
            sc.capture_region(sc.Region(0, 0, 4, 4), str(self.dir / "b.png"),
                              runner=self.writer(4, 4, payload=b"JPEGDATA" * 4))

    def test_no_output_file_is_rejected(self):
        with self.assertRaises(sc.CaptureError):
            sc.capture_region(sc.Region(0, 0, 4, 4), str(self.dir / "c.png"), runner=lambda s: 0)

    def test_output_must_be_png_path(self):
        with self.assertRaises(sc.CaptureError):
            sc.capture_region(sc.Region(0, 0, 4, 4), str(self.dir / "d.jpg"), runner=lambda s: 0)

    def test_output_directory_is_created(self):
        nested = self.dir / "deep" / "er" / "e.png"
        res = sc.capture_region(sc.Region(0, 0, 2, 2), str(nested), runner=self.writer(2, 2))
        self.assertTrue(Path(res.path).is_file())

    def test_is_png_false_for_missing_or_text(self):
        self.assertFalse(sc.is_png(str(self.dir / "missing.png")))
        text = self.dir / "t.png"
        text.write_text("not an image")
        self.assertFalse(sc.is_png(str(text)))


@unittest.skipUnless(shutil.which("powershell"), "PowerShell not available")
class RealCaptureTests(unittest.TestCase):
    def test_real_region_capture_produces_valid_png(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        try:
            sw, sh = sc._screen_size()
        except sc.CaptureError as exc:
            self.skipTest(f"no desktop session: {exc}")
        region = sc.validate_region(0, 0, min(64, sw), min(48, sh), sw, sh)
        res = sc.capture_region(region, str(Path(tmp.name) / "real.png"))
        self.assertTrue(sc.is_png(res.path))
        self.assertEqual((res.width, res.height), (region.width, region.height))
        self.assertGreater(res.size_bytes, 100)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-096-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
