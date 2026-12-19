"""WHISP-672: dependency license & security advisory scanner.

Detects licences from real licence text, applies allow/deny/copyleft
policies, matches advisories with Whisper semver ranges, honours
waivers, and checks the report's exit codes and renderers. The CLI is
exercised against a temporary lockfile.

Run: python tests/v10/test_whisp_672_audit.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.audit import (  # noqa: E402
    DEFAULT_ADVISORIES,
    SPDX_LICENSES,
    Advisory,
    AuditError,
    AuditReport,
    LicensePolicy,
    audit_packages,
    detect_license,
    license_info,
    load_advisories,
)
from whisper_lang.pkg.audit import main as audit_main  # noqa: E402

MIT_TEXT = """MIT License

Copyright (c) 2024 Whisper

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
"""

APACHE_TEXT = """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
"""

GPL3_TEXT = """                    GNU GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.
"""

BSD3_TEXT = """Copyright (c) 2024, Whisper
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice.
2. Redistributions in binary form must reproduce the above copyright notice.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software.
"""


def test_detect_license_from_real_texts():
    assert detect_license(MIT_TEXT) == "MIT"
    assert detect_license(APACHE_TEXT) == "Apache-2.0"
    assert detect_license(GPL3_TEXT) == "GPL-3.0"
    assert detect_license(BSD3_TEXT) == "BSD-3-Clause"
    assert detect_license("GNU AFFERO GENERAL PUBLIC LICENSE Version 3") == "AGPL-3.0"
    assert detect_license("GNU LESSER GENERAL PUBLIC LICENSE Version 3") == "LGPL-3.0"
    assert detect_license("Mozilla Public License Version 2.0") == "MPL-2.0"
    assert detect_license(
        "This is free and unencumbered software released into the public domain.") == "Unlicense"


def test_detect_license_from_package_field_and_aliases():
    assert detect_license("MIT") == "MIT"
    assert detect_license("mit") == "MIT"
    assert detect_license("Apache-2.0") == "Apache-2.0"
    assert detect_license("apache") == "Apache-2.0"
    assert detect_license("(MIT OR Apache-2.0)") in ("MIT", "Apache-2.0")
    assert detect_license("BSD-2-Clause") == "BSD-2-Clause"


def test_detect_license_unknown_and_empty():
    assert detect_license("") == "UNKNOWN"
    assert detect_license(None) == "UNKNOWN"
    assert detect_license("All rights reserved, contact legal@example.com") == "Proprietary"
    assert detect_license("some bespoke terms nobody has ever seen") == "UNKNOWN"


def test_license_metadata_and_placeholder():
    assert license_info("GPL-3.0").copyleft == "strong"
    assert license_info("MPL-2.0").copyleft == "weak"
    assert license_info("AGPL-3.0").copyleft == "network"
    assert license_info("MIT").copyleft == "none"
    assert "patent grant" in SPDX_LICENSES["Apache-2.0"].obligations
    placeholder = license_info("WTFPL-9000")
    assert placeholder.spdx == "WTFPL-9000"
    assert placeholder.copyleft == "none"


def test_policy_allow_deny_and_copyleft():
    default = LicensePolicy()
    assert default.check("MIT") is None
    assert default.check("GPL-3.0") is None
    permissive = LicensePolicy.permissive()
    assert permissive.check("MIT") is None
    assert "copyleft" in permissive.check("GPL-3.0")
    assert "copyleft" in permissive.check("LGPL-3.0")
    strict = LicensePolicy.strict_free()
    assert strict.check("MIT") is None
    assert "allow list" in strict.check("MPL-2.0")
    denied = LicensePolicy(denied=frozenset({"AGPL-3.0"}))
    assert "denied list" in denied.check("AGPL-3.0")
    assert "unrecognised" in LicensePolicy().check("UNKNOWN")
    assert LicensePolicy(allow_unknown=True).check("UNKNOWN") is None
    assert "proprietary" in LicensePolicy().check("Proprietary")


def test_advisory_validation_and_range_matching():
    advisory = Advisory("CVE-TEST-1", "pkg", ">=1.0.0, <1.5.0", "high", "boom", "1.5.0")
    assert advisory.affects("1.0.0")
    assert advisory.affects("1.4.9")
    assert not advisory.affects("1.5.0")
    assert not advisory.affects("0.9.9")
    # A prerelease of the fixed version is not covered by "<1.5.0".
    assert not advisory.affects("1.5.0-rc.1")
    for bad in (
        {"severity": "spicy"},
        {"affected": "not-a-range"},
    ):
        kwargs = dict(id="CVE-TEST-2", package="pkg", affected="<1.0.0", severity="low",
                      summary="x", fixed_in=None)
        kwargs.update(bad)
        try:
            Advisory(**kwargs)
        except AuditError:
            continue
        raise AssertionError(f"accepted invalid advisory {bad!r}")


def test_audit_finds_and_orders_advisories():
    report = audit_packages([
        {"name": "lodash", "version": "4.17.20", "license": "MIT"},
        {"name": "pyyaml", "version": "5.3.1", "license": "MIT"},
        {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
    ])
    ids = [f.advisory.id for f in report.findings]
    assert ids == ["CVE-2020-14343", "CVE-2021-23337"]   # critical before high
    assert report.severity_counts()["critical"] == 1
    assert report.severity_counts()["high"] == 1
    assert len(report.packages) == 3
    assert report.exit_code == 1
    assert not report.is_clean


def test_clean_report_and_fail_threshold():
    packages = [
        {"name": "lodash", "version": "4.17.21", "license": "MIT"},
        {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
    ]
    clean = audit_packages(packages)
    assert clean.is_clean and clean.exit_code == 0
    assert "result: clean" in clean.format_text()

    low = audit_packages([{"name": "pkg", "version": "1.0.0", "license": "MIT"}],
                         advisories=[Advisory("LOW-1", "pkg", "<1.0.1", "low", "minor bug")],
                         fail_on="high")
    assert low.exit_code == 0
    assert low.format_text().count("LOW-1") == 1
    strict_exit = audit_packages([{"name": "pkg", "version": "1.0.0", "license": "MIT"}],
                                 advisories=[Advisory("LOW-1", "pkg", "<1.0.1", "low", "bug")],
                                 fail_on="low")
    assert strict_exit.exit_code == 1


def test_licence_issues_fail_the_audit():
    report = audit_packages([
        {"name": "copyleft-lib", "version": "1.0.0", "license": "GPL-3.0"},
    ], policy=LicensePolicy.permissive())
    assert len(report.license_issues) == 1
    issue = report.license_issues[0]
    assert issue.package == "copyleft-lib" and issue.spdx == "GPL-3.0"
    assert "copyleft" in issue.reason
    assert report.exit_code == 1
    assert "[LICENSE]" in report.format_text()


def test_licence_text_is_detected_without_license_field():
    report = audit_packages([{"name": "x", "version": "1.0.0", "license_text": MIT_TEXT}],
                            policy=LicensePolicy.strict_free())
    assert report.license_issues == ()
    report_unknown = audit_packages([{"name": "y", "version": "1.0.0"}])
    assert report_unknown.license_issues[0].spdx == "UNKNOWN"
    assert report_unknown.exit_code == 1


def test_waivers_are_reported_but_do_not_fail():
    waivers = {"CVE-2021-23337": "not reachable in our templates"}
    report = audit_packages([{"name": "lodash", "version": "4.17.20", "license": "MIT"}],
                            waivers=waivers)
    assert len(report.waived_findings) == 1
    assert report.active_findings == ()
    assert report.exit_code == 0
    text = report.format_text()
    assert "(waived)" in text and "not reachable" in text
    data = report.to_dict()
    assert data["findings"][0]["waived"] is True
    assert data["findings"][0]["waiver_reason"] == "not reachable in our templates"


def test_report_dict_is_json_serialisable_and_stable():
    report = audit_packages([
        {"name": "axios", "version": "1.5.0", "license": "MIT"},
        {"name": "minimist", "version": "1.2.5", "license": "MIT"},
    ])
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["packages"] == 2
    assert payload["severity_counts"]["critical"] == 1
    assert {f["advisory"]["package"] for f in payload["findings"]} == {"axios", "minimist"}
    assert all("id" in f["advisory"] for f in payload["findings"])


def test_invalid_package_entries_rejected():
    for entry in ([], {"name": "x"}, {"name": "", "version": "1.0.0"},
                  {"name": "x", "version": "not-a-version"}, "nope"):
        try:
            audit_packages([entry])
        except AuditError:
            continue
        raise AssertionError(f"accepted invalid entry {entry!r}")
    try:
        audit_packages([{"name": "x", "version": "1.0.0"}], fail_on="extreme")
    except AuditError:
        pass
    else:
        raise AssertionError("accepted an unknown fail_on level")


def test_tuple_entries_and_extra_advisories():
    custom = Advisory("CUSTOM-1", "legacy", "<2.0.0", "moderate", "old parser")
    report = audit_packages([("legacy", "1.5.0", "MIT")], advisories=[custom])
    assert [f.advisory.id for f in report.findings] == ["CUSTOM-1"]
    assert report.findings[0].version == "1.5.0"


def test_load_advisories_roundtrip_and_errors():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "advisories.json"
        path.write_text(json.dumps({"advisories": [
            {"id": "CVE-X-1", "package": "thing", "affected": "<2.0.0",
             "severity": "high", "summary": "x", "fixed_in": "2.0.0"}]}), encoding="utf-8")
        loaded = load_advisories(path)
        assert len(loaded) == 1 and loaded[0].id == "CVE-X-1"
        assert loaded[0].affects("1.9.9")
        bad = Path(tmp) / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        try:
            load_advisories(bad)
        except AuditError:
            pass
        else:
            raise AssertionError("accepted invalid advisory JSON")
        missing = Path(tmp) / "missing.json"
        try:
            load_advisories(missing)
        except AuditError:
            pass
        else:
            raise AssertionError("accepted a missing advisory file")


def test_cli_reports_and_exit_codes():
    with tempfile.TemporaryDirectory() as tmp:
        lock = Path(tmp) / "whisper.lock.json"
        lock.write_text(json.dumps({
            "packages": [
                {"name": "lodash", "version": "4.17.20", "license": "MIT"},
                {"name": "pyyaml", "version": "5.4.0", "license": "MIT"},
            ]
        }), encoding="utf-8")
        assert audit_main([str(lock), "--json"]) == 1
        assert audit_main([str(lock), "--json",
                     "--waive", "CVE-2021-23337=not reachable"]) == 0
        assert audit_main([str(lock), "--waive", "CVE-2021-23337=not reachable",
                     "--fail-on", "critical"]) == 0
        assert audit_main([str(lock), "--allow", "MIT,ISC"]) == 1  # pyyaml 5.4 is clean, MIT ok
        assert audit_main([str(lock), "--allow", "Apache-2.0",
                     "--waive", "CVE-2021-23337=x"]) == 1  # MIT not in allow list
        empty = Path(tmp) / "empty.json"
        empty.write_text("{}", encoding="utf-8")
        assert audit_main([str(empty)]) == 2
        broken = Path(tmp) / "broken.json"
        broken.write_text("nope", encoding="utf-8")
        assert audit_main([str(broken)]) == 2


def test_default_advisories_are_well_formed():
    assert len(DEFAULT_ADVISORIES) >= 6
    ids = [a.id for a in DEFAULT_ADVISORIES]
    assert len(ids) == len(set(ids))
    for advisory in DEFAULT_ADVISORIES:
        assert advisory.severity in Advisory.SEVERITIES
        assert advisory.constraint is not None
    assert isinstance(AuditReport().severity_counts(), dict)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-672 PASS: license & advisory scanner ({len(tests)} tests)")
    print("WHISP672_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
