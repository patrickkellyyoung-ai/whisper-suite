"""Tests for the dependency license & THIRD_PARTY_NOTICES generator (WHISP2-101)."""

import importlib.metadata as md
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

from whisper_lang.swarm_sdk import wh_licenses as wl  # noqa: E402


class FakeDist:
    def __init__(self, metadata, version=None):
        self.metadata = metadata
        self.version = version


def pkg(name="demo", version="1.0", lic="MIT", **kw):
    return wl.PackageInfo(name=name, version=version, license=lic, **kw)


class LicenseNormalizationTests(unittest.TestCase):
    def test_normalize_aliases_and_classifiers(self):
        self.assertEqual(wl.normalize_license("MIT License"), "MIT")
        self.assertEqual(wl.normalize_license("Apache License, Version 2.0"), "Apache-2.0")
        self.assertEqual(wl.normalize_license("BSD License"), "BSD-3-Clause")
        self.assertEqual(wl.normalize_license("ISC License (ISCL)"), "ISC")
        self.assertEqual(wl.normalize_license("GPLv3"), "GPL-3.0-only")
        self.assertEqual(wl.normalize_license("AGPL-3.0"), "AGPL-3.0-only")
        self.assertEqual(wl.normalize_license("The Unlicense (Unlicense)"), "Unlicense")
        self.assertEqual(wl.normalize_license("Zlib"), "Zlib")
        self.assertEqual(wl.normalize_license("  MIT   License  "), "MIT")
        self.assertEqual(
            wl.normalize_license("", ["License :: OSI Approved :: MIT License"]), "MIT")
        self.assertEqual(
            wl.normalize_license("", ["License :: OSI Approved :: Apache Software License"]),
            "Apache-2.0")
        self.assertEqual(
            wl.normalize_license("", ["License :: OSI Approved :: GNU General Public License v3 (GPLv3)"]),
            "GPL-3.0-only")

    def test_normalize_expression_and_freetext(self):
        self.assertEqual(wl.normalize_license("MIT OR Apache-2.0"), "MIT OR Apache-2.0")
        self.assertEqual(wl.normalize_license("Apache-2.0 OR BSD-3-Clause"),
                         "Apache-2.0 OR BSD-3-Clause")
        self.assertEqual(wl.normalize_license("MIT AND GPL-3.0-only"),
                         "MIT AND GPL-3.0-only")
        freetext = "Permission is hereby granted, free of charge, to any person..."
        self.assertEqual(wl.normalize_license(freetext), "MIT")
        apache_blob = "Apache License\nVersion 2.0, January 2004\nhttp://..."
        self.assertEqual(wl.normalize_license(apache_blob), "Apache-2.0")
        self.assertEqual(wl.normalize_license(""), "UNKNOWN")
        self.assertEqual(wl.normalize_license(None), "UNKNOWN")
        self.assertEqual(wl.normalize_license("unknown"), "UNKNOWN")
        self.assertEqual(wl.normalize_license("Proprietary custom terms blah blah"), "UNKNOWN")

    def test_license_categories(self):
        self.assertEqual(wl.license_category("MIT"), "permissive")
        self.assertEqual(wl.license_category("Apache-2.0"), "permissive")
        self.assertEqual(wl.license_category("BSD-3-Clause"), "permissive")
        self.assertEqual(wl.license_category("MPL-2.0"), "weak-copyleft")
        self.assertEqual(wl.license_category("LGPL-3.0-only"), "weak-copyleft")
        self.assertEqual(wl.license_category("GPL-3.0-only"), "copyleft")
        self.assertEqual(wl.license_category("AGPL-3.0-only"), "network-copyleft")
        self.assertEqual(wl.license_category("Unlicense"), "public-domain")
        self.assertEqual(wl.license_category("UNKNOWN"), "unknown")
        self.assertEqual(wl.license_category(""), "unknown")
        self.assertEqual(wl.license_category("MIT OR GPL-3.0-only"), "permissive")
        self.assertEqual(wl.license_category("MIT AND GPL-3.0-only"), "copyleft")


class PackageInfoTests(unittest.TestCase):
    def test_package_validation_and_serialization(self):
        p = pkg("demo", "1.2.3", "MIT License", homepage="https://x", author="A",
                purpose="Demo", license_text="MIT text")
        self.assertEqual(p.license, "MIT License")   # direct construction keeps text
        self.assertEqual(p.category, "permissive")
        data = p.to_dict()
        self.assertEqual(data["name"], "demo")
        self.assertEqual(data["category"], "permissive")
        back = wl.PackageInfo.from_dict({**data, "license": "MIT License"})
        self.assertEqual(back.license, "MIT")
        self.assertEqual(back.name, "demo")
        json.dumps(data)
        with self.assertRaises(wl.LicenseError):
            wl.PackageInfo("", "1.0", "MIT")
        with self.assertRaises(wl.LicenseError):
            wl.PackageInfo("x", 1, "MIT")
        with self.assertRaises(wl.LicenseError):
            wl.PackageInfo.from_dict("nope")

    def test_from_distribution_metadata_variants(self):
        dist = FakeDist({
            "Name": "foo", "Version": "2.0", "License": "MIT License",
            "Home-page": "https://foo.example", "Author": "Foo Team",
            "Summary": "Does foo",
        })
        info = wl.from_distribution(dist)
        self.assertEqual(info.name, "foo")
        self.assertEqual(info.version, "2.0")
        self.assertEqual(info.license, "MIT")
        self.assertEqual(info.homepage, "https://foo.example")
        self.assertEqual(info.author, "Foo Team")
        self.assertEqual(info.purpose, "Does foo")

        dist2 = FakeDist({
            "Name": "bar", "Version": "3.1", "License": "",
            "Classifier": ["License :: OSI Approved :: Apache Software License"],
            "Project-URL": ["Docs, https://docs.example", "Homepage, https://bar.example"],
        }, version="3.1")
        info2 = wl.from_distribution(dist2)
        self.assertEqual(info2.license, "Apache-2.0")
        self.assertEqual(info2.homepage, "https://bar.example")

        expr = FakeDist({"Name": "baz", "License-Expression": "MIT OR Apache-2.0"})
        self.assertEqual(wl.from_distribution(expr).license, "MIT OR Apache-2.0")
        self.assertEqual(wl.from_distribution(expr).version, "0.0.0")

        with self.assertRaises(wl.LicenseError):
            wl.from_distribution(FakeDist({}))

    def test_collect_real_environment_dependency(self):
        installed = md.version("pytest")
        pkgs = wl.collect_environment_dependencies(["pytest"])
        self.assertEqual(len(pkgs), 1)
        self.assertEqual(pkgs[0].name.lower(), "pytest")
        self.assertEqual(pkgs[0].version, installed)
        self.assertNotEqual(pkgs[0].license, "UNKNOWN")
        # Duplicate names dedupe.
        again = wl.collect_environment_dependencies(["pytest", "pytest"])
        self.assertEqual(len(again), 1)

    def test_collect_environment_missing_and_invalid(self):
        with self.assertRaises(wl.LicenseError):
            wl.collect_environment_dependencies(["definitely-not-installed-xyz-123"])
        self.assertEqual(
            wl.collect_environment_dependencies(["definitely-not-installed-xyz-123"],
                                                strict=False), [])
        with self.assertRaises(wl.LicenseError):
            wl.collect_environment_dependencies([""])


class ImportScanningTests(unittest.TestCase):
    def test_find_imports_ast_scan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pkg").mkdir()
            (root / "pkg" / "a.py").write_text(
                "import os\nimport json\nimport pytest\nimport mypkg.sub\n", encoding="utf-8")
            (root / "pkg" / "b.py").write_text(
                "from . import sibling\nfrom .local import thing\n"
                "from thirdparty.lib import fn\n", encoding="utf-8")
            (root / "pkg" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
            mods = wl.find_imports([root])
            self.assertEqual(mods, ["mypkg", "pytest", "thirdparty"])
            self.assertEqual(wl.find_imports([root / "pkg" / "a.py"]),
                             ["mypkg", "pytest"])
            with self.assertRaises(wl.LicenseError):
                wl.find_imports([root / "missing.py"])

    def test_resolve_imports_with_injected_resolver(self):
        resolver = {
            "pytest": "pytest",
            "helper": "my-dist",
            "shared": ["dist-a", "dist-b"],
            "localpkg": None,
        }
        resolved = wl.resolve_imports(
            ["pytest", "helper", "shared", "localpkg", "unknownmod"], resolver=resolver)
        self.assertEqual(resolved, {
            "dist-a": ["shared"],
            "dist-b": ["shared"],
            "my-dist": ["helper"],
            "pytest": ["pytest"],
        })
        self.assertEqual(wl.resolve_imports([], resolver=resolver), {})


class PolicyTests(unittest.TestCase):
    def test_default_policy_allows_permissive_and_flags_restricted(self):
        packages = [
            pkg("mit-pkg", "1", "MIT"),
            pkg("apache-pkg", "1", "Apache-2.0"),
            pkg("mpl-pkg", "1", "MPL-2.0"),
            pkg("gpl-pkg", "1", "GPL-3.0-only"),
            pkg("agpl-pkg", "1", "AGPL-3.0-only"),
            pkg("mystery", "1", "UNKNOWN"),
        ]
        res = wl.check_policy(packages)
        allowed = {n for n, _ in res.allowed}
        denied = {n for n, _ in res.denied}
        unknown = {n for n, _ in res.unknown}
        self.assertEqual(allowed, {"mit-pkg", "apache-pkg", "mpl-pkg"})
        self.assertEqual(denied, {"gpl-pkg", "agpl-pkg"})
        self.assertEqual(unknown, {"mystery"})
        self.assertFalse(res.ok)
        data = res.as_dict()
        self.assertEqual(data["ok"], False)
        json.dumps(data)

    def test_or_and_expression_policy(self):
        self.assertTrue(wl.check_policy([pkg("or-pkg", lic="MIT OR GPL-3.0-only")]).ok)
        and_res = wl.check_policy([pkg("and-pkg", lic="MIT AND GPL-3.0-only")])
        self.assertFalse(and_res.ok)
        self.assertEqual([n for n, _ in and_res.denied], ["and-pkg"])

    def test_custom_policy_allow_deny_categories_unknown(self):
        pol = wl.LicensePolicy(allow={"GPL-3.0-only"})
        res = wl.check_policy([pkg("g", lic="GPL-3.0-only")], pol)
        self.assertTrue(res.ok)
        deny_pol = wl.LicensePolicy(deny={"MIT"})
        denied = wl.check_policy([pkg("m", lic="MIT")], deny_pol)
        self.assertFalse(denied.ok)
        self.assertEqual([n for n, _ in denied.denied], ["m"])
        strict_cats = wl.LicensePolicy(allow=set(), allowed_categories={"permissive"})
        weak = wl.check_policy([pkg("w", lic="MPL-2.0")], strict_cats)
        self.assertFalse(weak.ok)
        self.assertEqual([n for n, _ in weak.denied], ["w"])
        loose_unknown = wl.LicensePolicy(allow_unknown=True)
        unknown_res = wl.check_policy([pkg("u", lic="UNKNOWN")], loose_unknown)
        self.assertTrue(unknown_res.ok)
        self.assertEqual([n for n, _ in unknown_res.allowed], ["u"])


class NoticesTests(unittest.TestCase):
    def test_generate_notices_deterministic_and_complete(self):
        packages = [
            pkg("zeta", "0.9", "Apache-2.0", homepage="https://zeta.example",
                license_text="Apache text here"),
            pkg("alpha", "1.2.3", "MIT", author="A. Person", purpose="Alpha tool",
                homepage="https://alpha.example", license_text="MIT permission text"),
            pkg("mid", "2.0", "BSD-3-Clause", homepage="https://mid.example"),
        ]
        text = wl.generate_notices(packages, project_name="Whisper Lang",
                                   project_version="2.0.0",
                                   generated_at="2026-12-17T00:00:00Z")
        self.assertIn("# Third-Party Notices — Whisper Lang 2.0.0", text)
        self.assertIn("Generated: 2026-12-17T00:00:00Z", text)
        pos_a = text.index("`alpha`")
        pos_m = text.index("`mid`")
        pos_z = text.index("`zeta`")
        self.assertLess(pos_a, pos_m)
        self.assertLess(pos_m, pos_z)
        self.assertIn("| `alpha` | 1.2.3 | MIT | permissive |", text)
        self.assertIn("Author: A. Person", text)
        self.assertIn("MIT permission text", text)
        self.assertIn("Apache text here", text)
        self.assertIn("License text not bundled; see homepage.", text)
        self.assertIn("### alpha 1.2.3 — MIT", text)
        # Determinism: same input produces identical output.
        text2 = wl.generate_notices(list(reversed(packages)),
                                    project_name="Whisper Lang",
                                    project_version="2.0.0",
                                    generated_at="2026-12-17T00:00:00Z")
        self.assertEqual(text, text2)

    def test_notices_without_license_texts_and_escaping(self):
        packages = [pkg("pipe|pkg", "1.0", "MIT", homepage="https://x",
                        license_text="hidden text")]
        text = wl.generate_notices(packages, include_license_text=False)
        self.assertIn("`pipe\\|pkg`", text)
        self.assertNotIn("hidden text", text)
        self.assertNotIn("License Texts", text)

    def test_notices_unknown_and_policy_sections(self):
        packages = [pkg("good", "1", "MIT"), pkg("mystery", "1", "UNKNOWN")]
        text = wl.generate_notices(packages, policy=wl.LicensePolicy())
        self.assertIn("## Unknown Licenses Requiring Review", text)
        self.assertIn("`mystery`", text)
        self.assertIn("## Policy Check", text)
        self.assertIn("FAIL", text)
        self.assertIn("- unknown: `mystery` (UNKNOWN)", text)
        ok_text = wl.generate_notices([pkg("good", "1", "MIT")],
                                      policy=wl.LicensePolicy())
        self.assertIn("PASS — 1 package(s) allowed.", ok_text)
        denied_text = wl.generate_notices([pkg("g", "1", "GPL-3.0-only")],
                                          policy=wl.LicensePolicy())
        self.assertIn("- denied: `g` (GPL-3.0-only)", denied_text)

    def test_empty_packages_and_write_helpers(self):
        text = wl.generate_notices([])
        self.assertIn("No third-party dependencies.", text)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "THIRD_PARTY_NOTICES.md"
            written = wl.write_notices(text, out)
            self.assertEqual(written, out)
            raw = out.read_bytes()
            self.assertNotIn(b"\r\n", raw)
            self.assertEqual(raw.decode("utf-8"), text)
        js = wl.packages_to_json([pkg("a", "1", "MIT")])
        self.assertEqual(json.loads(js)[0]["license"], "MIT")
        with self.assertRaises(wl.LicenseError):
            wl.generate_notices([], project_name="")


class CliTests(unittest.TestCase):
    def test_cli_json_and_check_with_real_package(self):
        buf = StringIO()
        with redirect_stdout(buf):
            rc = wl.main(["--names", "pytest", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(len(data["packages"]), 1)
        self.assertEqual(data["packages"][0]["name"].lower(), "pytest")
        self.assertTrue(data["policy"]["ok"])
        buf = StringIO()
        with redirect_stdout(buf):
            rc = wl.main(["--names", "pytest", "--check"])
        self.assertEqual(rc, 0)

    def test_cli_notices_out_and_scan_stdlib_only(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "NOTICES.md"
            buf = StringIO()
            with redirect_stdout(buf):
                rc = wl.main(["--names", "pytest", "--notices-out", str(out)])
            self.assertEqual(rc, 0)
            text = out.read_text(encoding="utf-8")
            self.assertIn("# Third-Party Notices — Whisper Lang 2.0.0", text)
            self.assertIn("`pytest`", text)

            proj = Path(td) / "proj"
            proj.mkdir()
            (proj / "main.py").write_text("import json\nimport os\n", encoding="utf-8")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = wl.main(["--scan", str(proj), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["packages"], [])

    def test_cli_missing_package_error(self):
        err = StringIO()
        with redirect_stderr(err):
            rc = wl.main(["--names", "definitely-not-installed-xyz-123", "--json"])
        self.assertEqual(rc, 2)
        self.assertIn("not installed", err.getvalue())
        err = StringIO()
        with redirect_stderr(err):
            rc = wl.main(["--scan", "Z:/definitely/missing/path"])
        self.assertEqual(rc, 2)
        self.assertIn("not found", err.getvalue())

    def test_module_token(self):
        self.assertEqual(wl.PASS_TOKEN, "WHISP2_101_OK")


if __name__ == "__main__":
    unittest.main()
