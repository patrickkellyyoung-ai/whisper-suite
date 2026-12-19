"""WHISP-672: dependency license & security advisory scanner (``whisper pkg audit``).

Two questions are answered for every dependency:

**License.** ``detect_license`` identifies an SPDX license from licence
text or a package's ``license`` field by scoring distinctive phrases
(``"Permission is hereby granted, free of charge"`` -> MIT, the Apache
2.0 grant clause, GPL/AGPL preamble, MPL exhibit A, ...). Each SPDX id
carries metadata (kind, copyleft scope, obligations). ``LicensePolicy``
then decides if a licence is acceptable: an allow list, a deny list,
``allow_copyleft`` for weak/strong copyleft, and ``allow_unknown``.

**Security.** A small advisory database (``Advisory`` records with an
id, an affected version range expressed in Whisper semver syntax, a
severity and a fixed version) is matched against resolved versions. The
range matching imports :mod:`whisper_lang.pkg.semver`, so advisories
use exactly the same ``^1.2``/``>=1.0, <1.4`` grammar packages use.
Findings can be waived by id with a reason; waivers are reported, never
silently dropped.

``audit_packages`` combines both into an :class:`AuditReport` with
stable ordering, severity counts, a CI exit code (0 clean, 1 findings
at or above the fail level) and text/JSON renderers.

>>> report = audit_packages([{"name": "lodash", "version": "4.17.20",
...                           "license": "MIT"}])
>>> report.exit_code
1
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from whisper_lang.pkg.semver import Constraint, ConstraintError, Version, parse_constraint, parse_version

__all__ = [
    "AuditError",
    "LicenseInfo",
    "LicensePolicy",
    "Advisory",
    "Finding",
    "LicenseIssue",
    "AuditReport",
    "detect_license",
    "license_info",
    "load_advisories",
    "audit_packages",
    "main",
    "DEFAULT_ADVISORIES",
    "SPDX_LICENSES",
]


class AuditError(ValueError):
    """Invalid audit input (bad package entry, unreadable advisory file, ...)."""


# ---------------------------------------------------------------------------
# Licences
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseInfo:
    spdx: str
    name: str
    copyleft: str = "none"      # "none", "weak", "strong", "network"
    obligations: tuple = ()     # human-readable duties the user takes on

    def to_dict(self) -> dict:
        return {"spdx": self.spdx, "name": self.name, "copyleft": self.copyleft,
                "obligations": list(self.obligations)}


SPDX_LICENSES: dict[str, LicenseInfo] = {
    info.spdx: info
    for info in (
        LicenseInfo("MIT", "MIT License"),
        LicenseInfo("ISC", "ISC License"),
        LicenseInfo("BSD-2-Clause", "BSD 2-Clause \"Simplified\" License"),
        LicenseInfo("BSD-3-Clause", "BSD 3-Clause \"New\" License"),
        LicenseInfo("Apache-2.0", "Apache License 2.0",
                    obligations=("state changes", "include NOTICE file", "patent grant")),
        LicenseInfo("MPL-2.0", "Mozilla Public License 2.0", copyleft="weak",
                    obligations=("disclose modified MPL files",)),
        LicenseInfo("LGPL-3.0", "GNU Lesser General Public License v3.0", copyleft="weak",
                    obligations=("relinkable libraries", "disclose library changes")),
        LicenseInfo("GPL-3.0", "GNU General Public License v3.0", copyleft="strong",
                    obligations=("share source of derivative works",)),
        LicenseInfo("GPL-2.0", "GNU General Public License v2.0", copyleft="strong",
                    obligations=("share source of derivative works",)),
        LicenseInfo("AGPL-3.0", "GNU Affero General Public License v3.0", copyleft="network",
                    obligations=("share source with network users",)),
        LicenseInfo("Unlicense", "The Unlicense"),
        LicenseInfo("CC0-1.0", "Creative Commons Zero v1.0 Universal"),
        LicenseInfo("Proprietary", "Proprietary / All rights reserved"),
        LicenseInfo("UNKNOWN", "Unrecognised licence"),
    )
}

# Distinctive phrases per SPDX id. Order matters only for documentation;
# scoring is longest-match-per-phrase so a GPL preamble cannot be mistaken
# for an MIT grant.
_SIGNATURES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("AGPL-3.0", ("gnu affero general public license", "affero general public license")),
    ("LGPL-3.0", ("gnu lesser general public license", "gnu library general public license")),
    ("GPL-3.0", ("gnu general public license", "version 3, 29 june 2007")),
    ("GPL-2.0", ("gnu general public license, version 2", "version 2, june 1991")),
    ("MPL-2.0", ("mozilla public license version 2.0",
                 "mozilla public license, v. 2.0")),
    ("Apache-2.0", ("apache license", "version 2.0, january 2004",
                    "licensed under the apache license")),
    ("CC0-1.0", ("creative commons zero", "cc0 1.0 universal")),
    ("Unlicense", ("this is free and unencumbered software released into the public domain",)),
    ("BSD-3-Clause", ("redistribution and use in source and binary forms", "neither the name of")),
    ("BSD-2-Clause", ("redistribution and use in source and binary forms",)),
    ("ISC", ("permission to use, copy, modify, and/or distribute this software",)),
    ("MIT", ("permission is hereby granted, free of charge", "the software is provided \"as is\"")),
    ("Proprietary", ("all rights reserved", "proprietary and confidential")),
)


def license_info(spdx: str) -> LicenseInfo:
    """Metadata for an SPDX id (unknown ids get a placeholder record)."""
    key = (spdx or "").strip()
    if key in SPDX_LICENSES:
        return SPDX_LICENSES[key]
    upper = key.upper()
    for known in SPDX_LICENSES:
        if known.upper() == upper:
            return SPDX_LICENSES[known]
    return LicenseInfo(spdx=key or "UNKNOWN", name=f"Unknown licence {key or '<empty>'!r}",
                       copyleft="none")


def detect_license(text: str | None) -> str:
    """Best-effort SPDX identification from licence text or an SPDX-ish field."""
    if not text:
        return "UNKNOWN"
    raw = str(text).strip()
    if not raw:
        return "UNKNOWN"
    # A bare/compound SPDX expression: "MIT", "MIT OR Apache-2.0".
    candidates = [part.strip("() ") for part in raw.replace(" OR ", "|").split("|")]
    aliases = {"BSD3": "BSD-3-Clause", "BSD2": "BSD-2-Clause", "APACHE": "Apache-2.0",
               "APACHE2": "Apache-2.0", "GPL3": "GPL-3.0", "GPL2": "GPL-2.0",
               "LGPL3": "LGPL-3.0", "MPL2": "MPL-2.0", "AGPL3": "AGPL-3.0"}
    for candidate in candidates:
        if not candidate:
            continue
        upper = candidate.upper()
        for known in SPDX_LICENSES:
            if known.upper() == upper:
                return known
        if upper in aliases:
            return aliases[upper]
    lowered = " ".join(raw.lower().replace("\r", " ").replace("\n", " ").split())
    best: tuple[int, str] | None = None
    for spdx, phrases in _SIGNATURES:
        score = sum(len(phrase) for phrase in phrases if phrase in lowered)
        if score and (best is None or score > best[0]):
            best = (score, spdx)
    return best[1] if best else "UNKNOWN"


@dataclass(frozen=True)
class LicensePolicy:
    """Which licences a project accepts."""

    allowed: frozenset | None = None      # None = allow anything not denied
    denied: frozenset = frozenset()
    allow_copyleft: bool = True
    allow_unknown: bool = False
    copyleft_levels: tuple = ("weak", "strong", "network")

    @classmethod
    def permissive(cls) -> "LicensePolicy":
        return cls(allowed=None, allow_copyleft=False)

    @classmethod
    def strict_free(cls) -> "LicensePolicy":
        return cls(allowed=frozenset({"MIT", "ISC", "BSD-2-Clause", "BSD-3-Clause",
                                      "Apache-2.0", "Unlicense", "CC0-1.0"}))

    def check(self, spdx: str) -> str | None:
        """Return a rejection reason, or ``None`` when the licence is allowed."""
        normalized = license_info(spdx).spdx
        if normalized in self.denied:
            return f"{normalized} is on the denied list"
        if normalized == "UNKNOWN":
            return None if self.allow_unknown else "licence is unrecognised (allow_unknown=False)"
        if normalized == "Proprietary" and (self.allowed is None or
                                            normalized not in self.allowed):
            return "proprietary licence"
        if normalized in self.denied:
            return f"{normalized} is on the denied list"
        copyleft = license_info(normalized).copyleft
        if copyleft in self.copyleft_levels and not self.allow_copyleft:
            return f"{normalized} is {copyleft} copyleft (allow_copyleft=False)"
        if self.allowed is not None and normalized not in self.allowed:
            return f"{normalized} is not in the allow list ({', '.join(sorted(self.allowed))})"
        return None


# ---------------------------------------------------------------------------
# Advisories
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Advisory:
    id: str
    package: str
    affected: str                 # semver range, e.g. ">=1.0.0, <1.4.2"
    severity: str                 # low | moderate | high | critical
    summary: str
    fixed_in: str | None = None

    SEVERITIES = ("low", "moderate", "high", "critical")

    def __post_init__(self) -> None:
        if self.severity not in self.SEVERITIES:
            raise AuditError(f"advisory {self.id}: unknown severity {self.severity!r}")
        try:
            parse_constraint(self.affected)
        except ConstraintError as exc:
            raise AuditError(f"advisory {self.id}: bad affected range: {exc}") from exc

    @property
    def constraint(self) -> Constraint:
        return parse_constraint(self.affected)

    def affects(self, version: str | Version) -> bool:
        parsed = parse_version(version) if isinstance(version, str) else version
        return self.constraint.allows(parsed)

    def to_dict(self) -> dict:
        return {"id": self.id, "package": self.package, "affected": self.affected,
                "severity": self.severity, "summary": self.summary,
                "fixed_in": self.fixed_in}


#: A small seeded database. Real-world ranges, kept deliberately short so the
#: scanner is deterministic; production users pass their own via
#: ``--advisories``/``load_advisories``.
DEFAULT_ADVISORIES: tuple[Advisory, ...] = (
    Advisory("CVE-2021-23337", "lodash", "<4.17.21", "high",
             "command injection via template", "4.17.21"),
    Advisory("CVE-2022-0323", "js-yaml", "<3.14.0", "high",
             "prototype pollution in merge", "3.14.0"),
    Advisory("CVE-2023-32681", "requests", ">=2.3.0, <2.31.0", "moderate",
             "Proxy-Authorization header leak on redirect", "2.31.0"),
    Advisory("CVE-2020-14343", "pyyaml", "<5.4", "critical",
             "arbitrary code execution via unsafe loader", "5.4"),
    Advisory("CVE-2024-22195", "jinja2", "<3.1.3", "moderate",
             "XML attribute injection in sandboxed templates", "3.1.3"),
    Advisory("GHSA-3xgq-45jj-v275", "minimist", "<1.2.6", "critical",
             "prototype pollution", "1.2.6"),
    Advisory("CVE-2021-3807", "ansi-regex", ">=3.0.0, <5.0.1", "high",
             "ReDoS via crafted ANSI escape", "5.0.1"),
    Advisory("CVE-2023-45857", "axios", ">=1.0.0, <1.6.0", "high",
             "CSRF token leaked to third-party hosts", "1.6.0"),
)


def load_advisories(path: str | Path) -> list[Advisory]:
    """Load an advisory JSON file: ``{"advisories": [{...}, ...]}`` or a bare list."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read advisories from {path}: {exc}") from exc
    records = data.get("advisories") if isinstance(data, Mapping) else data
    if not isinstance(records, list):
        raise AuditError(f"{path}: expected a list of advisories")
    advisories = []
    for record in records:
        if not isinstance(record, Mapping):
            raise AuditError(f"{path}: advisory entries must be objects")
        try:
            advisories.append(Advisory(
                id=str(record["id"]), package=str(record["package"]),
                affected=str(record["affected"]), severity=str(record.get("severity", "moderate")),
                summary=str(record.get("summary", "")),
                fixed_in=None if record.get("fixed_in") is None else str(record["fixed_in"]),
            ))
        except KeyError as exc:
            raise AuditError(f"{path}: advisory missing field {exc}") from exc
    return advisories


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    advisory: Advisory
    version: str
    waived: bool = False
    waiver_reason: str = ""

    @property
    def severity(self) -> str:
        return self.advisory.severity

    def to_dict(self) -> dict:
        data = {"advisory": self.advisory.to_dict(), "version": self.version,
                "waived": self.waived}
        if self.waived:
            data["waiver_reason"] = self.waiver_reason
        return data

    def __str__(self) -> str:
        state = " (waived)" if self.waived else ""
        fixed = f" fixed in {self.advisory.fixed_in}" if self.advisory.fixed_in else ""
        return (f"[{self.severity.upper()}] {self.advisory.package} {self.version}: "
                f"{self.advisory.id} {self.advisory.summary}{fixed}{state}")


@dataclass(frozen=True)
class LicenseIssue:
    package: str
    version: str
    spdx: str
    reason: str

    def to_dict(self) -> dict:
        return {"package": self.package, "version": self.version, "spdx": self.spdx,
                "reason": self.reason}

    def __str__(self) -> str:
        return f"[LICENSE] {self.package} {self.version}: {self.spdx} - {self.reason}"


@dataclass
class AuditReport:
    packages: tuple = ()
    findings: tuple = ()
    license_issues: tuple = ()
    fail_on: str = "low"

    SEVERITY_ORDER = ("low", "moderate", "high", "critical")

    @property
    def active_findings(self) -> tuple:
        return tuple(f for f in self.findings if not f.waived)

    @property
    def waived_findings(self) -> tuple:
        return tuple(f for f in self.findings if f.waived)

    def severity_counts(self, include_waived: bool = False) -> dict:
        counts = {level: 0 for level in self.SEVERITY_ORDER}
        for finding in self.findings:
            if finding.waived and not include_waived:
                continue
            counts[finding.severity] += 1
        return counts

    @property
    def is_clean(self) -> bool:
        return not self.active_findings and not self.license_issues

    @property
    def exit_code(self) -> int:
        """0 clean, 1 bad licence or an unwaived finding at/above ``fail_on``."""
        if self.license_issues:
            return 1
        threshold = self.SEVERITY_ORDER.index(self.fail_on)
        for finding in self.active_findings:
            if self.SEVERITY_ORDER.index(finding.severity) >= threshold:
                return 1
        return 0

    def to_dict(self) -> dict:
        return {
            "packages": len(self.packages),
            "clean": self.is_clean,
            "exit_code": self.exit_code,
            "severity_counts": self.severity_counts(),
            "findings": [f.to_dict() for f in self.findings],
            "license_issues": [i.to_dict() for i in self.license_issues],
        }

    def format_text(self) -> str:
        lines = [f"whisper pkg audit: {len(self.packages)} package(s)"]
        counts = self.severity_counts()
        lines.append("advisories: " + ", ".join(f"{k}={v}" for k, v in counts.items())
                     if self.active_findings else "advisories: none")
        for finding in self.active_findings:
            lines.append(f"  {finding}")
        for finding in self.waived_findings:
            lines.append(f"  {finding} [{finding.waiver_reason}]")
        if self.license_issues:
            lines.append("licence issues:")
            for issue in self.license_issues:
                lines.append(f"  {issue}")
        elif not self.active_findings:
            lines.append("result: clean")
        if not self.is_clean:
            lines.append(f"result: FAILED ({self.exit_code})")
        return "\n".join(lines)


def _package_entry(entry: Mapping | tuple) -> tuple[str, str, str, str]:
    """Normalise one package entry to (name, version, license_text, license_field)."""
    if isinstance(entry, Mapping):
        name = str(entry.get("name", "")).strip()
        version = str(entry.get("version", "")).strip()
        licence = str(entry.get("license", entry.get("licence", ""))).strip()
        licence_text = str(entry.get("license_text", "") or "")
    elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
        name, version = str(entry[0]).strip(), str(entry[1]).strip()
        licence = str(entry[2]).strip() if len(entry) > 2 else ""
        licence_text = ""
    else:
        raise AuditError(f"invalid package entry {entry!r}: expected {{name, version, license}}")
    if not name or not version:
        raise AuditError(f"invalid package entry {entry!r}: name and version are required")
    try:
        parse_version(version)
    except ValueError as exc:
        raise AuditError(f"invalid version for {name}: {exc}") from exc
    return name, version, licence_text, licence


def audit_packages(packages: Iterable[Mapping | tuple],
                   advisories: Sequence[Advisory] = DEFAULT_ADVISORIES,
                   policy: LicensePolicy | None = None,
                   waivers: Mapping[str, str] | None = None,
                   fail_on: str = "low") -> AuditReport:
    """Audit package entries ``{name, version, license[, license_text]}``."""
    policy = policy or LicensePolicy()
    waivers = dict(waivers or {})
    if fail_on not in AuditReport.SEVERITY_ORDER:
        raise AuditError(f"fail_on must be one of {', '.join(AuditReport.SEVERITY_ORDER)}")
    entries = []
    findings: list[Finding] = []
    license_issues: list[LicenseIssue] = []
    by_package: dict[str, list[Advisory]] = {}
    for advisory in advisories:
        by_package.setdefault(advisory.package, []).append(advisory)
    for entry in packages:
        name, version, licence_text, licence = _package_entry(entry)
        entries.append((name, version))
        spdx = detect_license(licence or licence_text)
        reason = policy.check(spdx)
        if reason:
            license_issues.append(LicenseIssue(name, version, spdx, reason))
        matching = by_package.get(name, ())
        parsed = parse_version(version)
        for advisory in sorted(matching, key=lambda a: a.id):
            if not advisory.affects(parsed):
                continue
            waived = advisory.id in waivers
            findings.append(Finding(advisory, version, waived,
                                    waivers.get(advisory.id, "")))
    findings.sort(key=lambda f: (("critical", "high", "moderate", "low").index(f.severity),
                                 f.advisory.package, f.advisory.id))
    license_issues.sort(key=lambda i: (i.package, i.spdx))
    return AuditReport(tuple(entries), tuple(findings), tuple(license_issues), fail_on)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m whisper_lang.pkg.audit LOCK.json``."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="whisper pkg audit",
                                     description="license & security advisory scan")
    parser.add_argument("lockfile", help="JSON file with a 'packages' list")
    parser.add_argument("--advisories", default=None, help="extra advisory JSON file")
    parser.add_argument("--allow", default="", help="comma separated SPDX allow list")
    parser.add_argument("--deny", default="", help="comma separated SPDX deny list")
    parser.add_argument("--no-copyleft", action="store_true")
    parser.add_argument("--allow-unknown", action="store_true")
    parser.add_argument("--waive", action="append", default=[],
                        help="ADVISORY-ID=reason")
    parser.add_argument("--fail-on", default="low",
                        choices=list(AuditReport.SEVERITY_ORDER))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        data = json.loads(Path(args.lockfile).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"whisper pkg audit: cannot read {args.lockfile}: {exc}", file=sys.stderr)
        return 2
    packages = data.get("packages") if isinstance(data, Mapping) else data
    if not isinstance(packages, list):
        print("whisper pkg audit: expected a 'packages' list", file=sys.stderr)
        return 2
    advisories = list(DEFAULT_ADVISORIES)
    if args.advisories:
        try:
            advisories += load_advisories(args.advisories)
        except AuditError as exc:
            print(f"whisper pkg audit: {exc}", file=sys.stderr)
            return 2
    waivers = {}
    for item in args.waive:
        key, _, reason = item.partition("=")
        waivers[key.strip()] = reason.strip() or "waived"
    policy = LicensePolicy(
        allowed=frozenset(x.strip() for x in args.allow.split(",") if x.strip()) or None,
        denied=frozenset(x.strip() for x in args.deny.split(",") if x.strip()),
        allow_copyleft=not args.no_copyleft,
        allow_unknown=args.allow_unknown,
    )
    try:
        report = audit_packages(packages, advisories, policy, waivers, args.fail_on)
    except AuditError as exc:
        print(f"whisper pkg audit: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.format_text())
    return report.exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
