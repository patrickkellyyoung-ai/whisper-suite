"""Tests for the VS Code .vsix packager and smoke check (WHISP2-123)."""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vscode_vsix as V  # noqa: E402

GOOD_PKG = {
    "name": "whisper-lang",
    "displayName": "Whisper Lang",
    "description": "Syntax and hover support for Whisper Lang.",
    "publisher": "whisper-lang-dev",
    "version": "2.0.0",
    "engines": {"vscode": "^1.80.0"},
    "main": "./out/extension.js",
}


def _make_ext(root: Path, pkg=None, with_main=True, main_text="exports.activate = () => {};\n"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "package.json").write_text(json.dumps(pkg if pkg is not None else GOOD_PKG), encoding="utf-8")
    if with_main:
        (root / "out").mkdir(exist_ok=True)
        (root / "out" / "extension.js").write_text(main_text, encoding="utf-8")
    (root / "README.md").write_text("# Whisper Lang\n", encoding="utf-8")
    return root


class ManifestValidationTests(unittest.TestCase):
    def test_valid_manifest_loads(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            pkg = V.load_manifest(_make_ext(Path(d) / "ext"))
            self.assertEqual(pkg["name"], "whisper-lang")

    def test_package_json_with_utf8_bom_is_accepted(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            src = _make_ext(Path(d) / "e")
            (src / "package.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(GOOD_PKG).encode("utf-8"))
            self.assertEqual(V.load_manifest(src)["name"], "whisper-lang")

    def test_missing_package_json(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            with self.assertRaises(V.VsixError):
                V.load_manifest(d)

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            Path(d, "package.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(V.VsixError):
                V.load_manifest(d)

    def test_each_required_field_is_enforced(self):
        for field in V.REQUIRED_FIELDS:
            with self.subTest(field=field):
                pkg = dict(GOOD_PKG)
                del pkg[field]
                with tempfile.TemporaryDirectory(prefix="vsix_") as d:
                    with self.assertRaises(V.VsixError):
                        V.load_manifest(_make_ext(Path(d) / "e", pkg=pkg))

    def test_bad_name_rejected(self):
        pkg = dict(GOOD_PKG, name="Whisper Lang!")
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            with self.assertRaises(V.VsixError):
                V.load_manifest(_make_ext(Path(d) / "e", pkg=pkg))

    def test_version_must_be_semver_triplet(self):
        for bad in ("2.0", "v2.0.0", "2.0.0-beta"):
            with self.subTest(version=bad):
                pkg = dict(GOOD_PKG, version=bad)
                with tempfile.TemporaryDirectory(prefix="vsix_") as d:
                    with self.assertRaises(V.VsixError):
                        V.load_manifest(_make_ext(Path(d) / "e", pkg=pkg))

    def test_engines_must_name_vscode(self):
        pkg = dict(GOOD_PKG, engines={"node": ">=18"})
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            with self.assertRaises(V.VsixError):
                V.load_manifest(_make_ext(Path(d) / "e", pkg=pkg))

    def test_missing_main_entry_rejected(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            with self.assertRaises(V.VsixError):
                V.load_manifest(_make_ext(Path(d) / "e", with_main=False))

    def test_empty_main_entry_rejected(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            with self.assertRaises(V.VsixError):
                V.load_manifest(_make_ext(Path(d) / "e", main_text=""))


class PackageAndSmokeTests(unittest.TestCase):
    def test_package_then_smoke_round_trip(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            src = _make_ext(Path(d) / "ext")
            out = V.package(src, Path(d) / "dist" / "whisper-lang-2.0.0.vsix")
            info = V.smoke(out)
            self.assertEqual(info["name"], "whisper-lang")
            self.assertEqual(info["version"], "2.0.0")
            self.assertEqual(info["main"], "extension/out/extension.js")

    def test_archive_layout_is_the_vsix_layout(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            out = V.package(_make_ext(Path(d) / "ext"), Path(d) / "x.vsix")
            with zipfile.ZipFile(out) as zf:
                names = set(zf.namelist())
            self.assertIn("extension.vsixmanifest", names)
            self.assertIn("[Content_Types].xml", names)
            self.assertIn("extension/package.json", names)
            self.assertIn("extension/out/extension.js", names)
            self.assertIn("extension/README.md", names)

    def test_manifest_xml_carries_identity(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            out = V.package(_make_ext(Path(d) / "ext"), Path(d) / "x.vsix")
            with zipfile.ZipFile(out) as zf:
                xml = zf.read("extension.vsixmanifest").decode("utf-8")
            self.assertIn('Id="whisper-lang"', xml)
            self.assertIn('Version="2.0.0"', xml)
            self.assertIn('Publisher="whisper-lang-dev"', xml)
            self.assertIn("Whisper Lang", xml)

    def test_hidden_files_are_not_packaged(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            src = _make_ext(Path(d) / "ext")
            (src / ".secret").write_text("token=abc", encoding="utf-8")
            out = V.package(src, Path(d) / "x.vsix")
            with zipfile.ZipFile(out) as zf:
                self.assertFalse(any(".secret" in n for n in zf.namelist()))

    def test_output_must_end_in_vsix(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            with self.assertRaises(V.VsixError):
                V.package(_make_ext(Path(d) / "ext"), Path(d) / "x.zip")

    def test_smoke_rejects_a_non_zip(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            p = Path(d) / "bad.vsix"
            p.write_text("plain text", encoding="utf-8")
            with self.assertRaises(V.VsixError):
                V.smoke(p)

    def test_smoke_rejects_missing_layout_members(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            p = Path(d) / "partial.vsix"
            with zipfile.ZipFile(p, "w") as zf:
                zf.writestr("extension/package.json", json.dumps(GOOD_PKG))
            with self.assertRaises(V.VsixError):
                V.smoke(p)

    def test_smoke_rejects_identity_mismatch(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            out = V.package(_make_ext(Path(d) / "ext"), Path(d) / "x.vsix")
            tampered = Path(d) / "tampered.vsix"
            with zipfile.ZipFile(out) as src, zipfile.ZipFile(tampered, "w") as dst:
                for item in src.infolist():
                    data = src.read(item.filename)
                    if item.filename == "extension.vsixmanifest":
                        data = data.replace(b'Version="2.0.0"', b'Version="9.9.9"')
                    dst.writestr(item.filename, data)
            with self.assertRaises(V.VsixError):
                V.smoke(tampered)

    def test_smoke_rejects_empty_main_entry_in_archive(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            out = V.package(_make_ext(Path(d) / "ext"), Path(d) / "x.vsix")
            emptied = Path(d) / "emptied.vsix"
            with zipfile.ZipFile(out) as src, zipfile.ZipFile(emptied, "w") as dst:
                for item in src.infolist():
                    data = b"" if item.filename == "extension/out/extension.js" else src.read(item.filename)
                    dst.writestr(item.filename, data)
            with self.assertRaises(V.VsixError):
                V.smoke(emptied)

    def test_package_refuses_invalid_source(self):
        with tempfile.TemporaryDirectory(prefix="vsix_") as d:
            with self.assertRaises(V.VsixError):
                V.package(d, Path(d) / "x.vsix")


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (ManifestValidationTests, PackageAndSmokeTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("VSIX_TESTS_OK: packager and smoke verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
