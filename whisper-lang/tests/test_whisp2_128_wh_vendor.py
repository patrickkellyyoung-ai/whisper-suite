"""Tests for whisper_lang/ecosystem/wh_vendor.py (WHISP2-128-R2).

Covers the happy path (vendor, lock, offline verify), every refusal that protects
an air-gapped build (URL sources, absolute paths, path escapes, bad names, duplicate
names, malformed or mismatched pins, missing sources, no manifest, invalid manifest),
the guarantee that a refused vendor writes nothing into the output folder, tamper and
missing-file detection in verify, and the CLI's exit status.

Run:  python -I tests\\test_whisp2_128_wh_vendor.py   (prints WHISP2-128-R2 PASS)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ECO = ROOT / "whisper_lang" / "ecosystem"
if str(ECO) not in sys.path:
    sys.path.insert(0, str(ECO))

import wh_vendor as wv  # noqa: E402

LIB_BYTES = b"fn add_one(n) -> i64:\n    return n + 1\n"


def pin_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ProjectFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="wh_vendor_"))
        self.project = self.tmp / "project"
        (self.project / "libs").mkdir(parents=True)
        (self.project / "libs" / "geo_utils.wh").write_bytes(LIB_BYTES)
        self.out = self.tmp / "airgap"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def manifest(self, deps):
        (self.project / wv.MANIFEST).write_text(json.dumps({"dependencies": deps}), encoding="utf-8")

    def good_dep(self, **overrides):
        dep = {"name": "geo_utils", "source": "libs/geo_utils.wh", "sha256": pin_of(LIB_BYTES)}
        dep.update(overrides)
        return dep

    def assert_refused(self, deps):
        self.manifest(deps)
        with self.assertRaises(wv.VendorError):
            wv.vendor(self.project, self.out)
        self.assertFalse((self.out / "vendor").exists(), "refused vendor wrote files")
        self.assertFalse((self.out / wv.LOCK).exists(), "refused vendor wrote a lock")


class HappyPathTests(ProjectFixture):
    def test_vendor_copies_the_file_and_records_its_pin(self):
        self.manifest([self.good_dep()])
        lock = wv.vendor(self.project, self.out)
        self.assertEqual(lock["dependencies"][0]["file"], "vendor/geo_utils/geo_utils.wh")
        copied = (self.out / "vendor" / "geo_utils" / "geo_utils.wh").read_bytes()
        self.assertEqual(copied, LIB_BYTES)
        recorded = json.loads((self.out / wv.LOCK).read_text(encoding="utf-8"))
        self.assertEqual(recorded["dependencies"][0]["sha256"], pin_of(LIB_BYTES))

    def test_verify_is_clean_after_a_fresh_vendor(self):
        self.manifest([self.good_dep()])
        wv.vendor(self.project, self.out)
        self.assertEqual(wv.verify(self.out), [])

    def test_verify_detects_a_tampered_vendored_file(self):
        self.manifest([self.good_dep()])
        wv.vendor(self.project, self.out)
        (self.out / "vendor" / "geo_utils" / "geo_utils.wh").write_bytes(b"changed\n")
        self.assertEqual(wv.verify(self.out),
                         ["geo_utils: vendored file changed since it was pinned"])

    def test_verify_detects_a_missing_vendored_file(self):
        self.manifest([self.good_dep()])
        wv.vendor(self.project, self.out)
        (self.out / "vendor" / "geo_utils" / "geo_utils.wh").unlink()
        self.assertEqual(wv.verify(self.out), ["geo_utils: vendored file is missing"])

    def test_verify_without_a_lock_is_an_error(self):
        with self.assertRaises(wv.VendorError):
            wv.verify(self.out)


class RefusalTests(ProjectFixture):
    def test_url_source_is_refused(self):
        self.assert_refused([self.good_dep(source="https://example.com/geo_utils.wh")])

    def test_absolute_source_is_refused(self):
        self.assert_refused([self.good_dep(source=str(self.project / "libs" / "geo_utils.wh"))])

    def test_path_escape_is_refused(self):
        (self.tmp / "secret.wh").write_bytes(LIB_BYTES)
        self.assert_refused([self.good_dep(source="../secret.wh", sha256=pin_of(LIB_BYTES))])

    def test_name_that_is_not_an_identifier_is_refused(self):
        self.assert_refused([self.good_dep(name="../escape")])
        self.assert_refused([self.good_dep(name="has space")])

    def test_duplicate_name_is_refused(self):
        self.assert_refused([self.good_dep(), self.good_dep()])

    def test_malformed_pin_is_refused(self):
        self.assert_refused([self.good_dep(sha256="ABC")])
        self.assert_refused([self.good_dep(sha256="z" * 64)])
        self.assert_refused([self.good_dep(sha256=pin_of(LIB_BYTES).upper())])

    def test_pin_that_does_not_match_the_file_is_refused(self):
        self.assert_refused([self.good_dep(sha256="0" * 64)])

    def test_missing_source_is_refused(self):
        self.assert_refused([self.good_dep(source="libs/nope.wh")])

    def test_nothing_is_written_when_one_of_several_dependencies_is_bad(self):
        (self.project / "libs" / "other.wh").write_bytes(LIB_BYTES)
        self.assert_refused([
            self.good_dep(),
            {"name": "other", "source": "https://example.com/x.wh", "sha256": pin_of(LIB_BYTES)},
        ])


class ManifestErrorTests(ProjectFixture):
    def test_missing_manifest_is_refused(self):
        with self.assertRaises(wv.VendorError):
            wv.vendor(self.project, self.out)

    def test_invalid_json_manifest_is_refused(self):
        (self.project / wv.MANIFEST).write_text("{not json", encoding="utf-8")
        with self.assertRaises(wv.VendorError):
            wv.vendor(self.project, self.out)

    def test_manifest_without_a_dependencies_list_is_refused(self):
        (self.project / wv.MANIFEST).write_text(json.dumps({"deps": []}), encoding="utf-8")
        with self.assertRaises(wv.VendorError):
            wv.vendor(self.project, self.out)


class CliTests(ProjectFixture):
    def test_cli_verify_exits_nonzero_on_tamper(self):
        self.manifest([self.good_dep()])
        wv.vendor(self.project, self.out)
        self.assertEqual(wv.main(["verify", str(self.out)]), 0)
        (self.out / "vendor" / "geo_utils" / "geo_utils.wh").write_bytes(b"x")
        self.assertEqual(wv.main(["verify", str(self.out)]), 1)

    def test_cli_vendor_reports_success(self):
        self.manifest([self.good_dep()])
        self.assertEqual(wv.main(["vendor", str(self.project), str(self.out)]), 0)
        self.assertEqual(wv.verify(self.out), [])


def main() -> int:
    suite = __import__("unittest").defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = __import__("unittest").TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-128-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
