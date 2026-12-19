"""Automatic dependency license & THIRD_PARTY_NOTICES generator (WHISP2-101).

Whisper Lang v2.0 Pillar 3: swarm tooling. Discovers third-party dependencies,
normalizes their licenses to SPDX-style identifiers, checks them against a
configurable policy, and generates a deterministic Markdown
``THIRD_PARTY_NOTICES`` document.

Components:
  * ``PackageInfo`` — name, version, license, homepage, author, purpose,
    license_text, source.
  * ``normalize_license`` / ``license_category`` — map PyPI ``License`` fields,
    SPDX expressions and Trove classifiers to canonical ids and categories
    (permissive / weak-copyleft / copyleft / network-copyleft / public-domain /
    unknown / other).
  * ``from_distribution`` / ``collect_environment_dependencies`` — read real
    installed package metadata via ``importlib.metadata``.
  * ``find_imports`` / ``resolve_imports`` — AST-scan Python project files for
    third-party imports and map modules to distributions (stdlib/local skipped;
    resolver injectable for tests).
  * ``LicensePolicy`` / ``check_policy`` — allow/deny evaluation including SPDX
    OR/AND expressions; unknown licenses flagged for review.
  * ``generate_notices`` / ``write_notices`` — Markdown attribution with
    summary table + license texts + optional policy result.
  * ``packages_to_json`` and CLI:

      python wh_licenses.py [--names PKG ...] [--scan DIR] [--json]
                            [--notices-out FILE] [--check]
                            [--project-name NAME] [--project-version VER]

Exit codes: 0 ok, 1 policy check failed, 2 read/discovery error.
No args runs the bundled unittest suite (WHISP2_101_OK).
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata as md
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

PASS_TOKEN = "WHISP2_101_OK"

DEFAULT_ALLOWED_LICENSES = frozenset({
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0",
    "PSF-2.0", "Unlicense", "Zlib", "0BSD", "Public-Domain",
})

_LICENSE_ALIASES = {
    "mit": "MIT",
    "mit license": "MIT",
    "expat": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    "bsd license": "BSD-3-Clause",
    "isc": "ISC",
    "isc license": "ISC",
    "isc license (iscl)": "ISC",
    "mpl-2.0": "MPL-2.0",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
    "mozilla public license 2.0": "MPL-2.0",
    "psf-2.0": "PSF-2.0",
    "psf license": "PSF-2.0",
    "python software foundation license": "PSF-2.0",
    "gpl-2.0-only": "GPL-2.0-only",
    "gplv2": "GPL-2.0-only",
    "gnu general public license v2 (gplv2)": "GPL-2.0-only",
    "gpl-3.0-only": "GPL-3.0-only",
    "gpl-3.0": "GPL-3.0-only",
    "gplv3": "GPL-3.0-only",
    "gnu general public license v3 (gplv3)": "GPL-3.0-only",
    "gnu general public license v3": "GPL-3.0-only",
    "lgpl-2.1-only": "LGPL-2.1-only",
    "lgpl-3.0-only": "LGPL-3.0-only",
    "lgplv3": "LGPL-3.0-only",
    "gnu lesser general public license v3 (lgplv3)": "LGPL-3.0-only",
    "gnu lesser general public license v2 or later (lgplv2+)": "LGPL-2.0-or-later",
    "agpl-3.0": "AGPL-3.0-only",
    "agpl-3.0-only": "AGPL-3.0-only",
    "gnu affero general public license v3": "AGPL-3.0-only",
    "unlicense": "Unlicense",
    "the unlicense (unlicense)": "Unlicense",
    "zlib": "Zlib",
    "zlib license": "Zlib",
    "zlib/libpng license": "Zlib",
    "0bsd": "0BSD",
    "bsd zero clause license": "0BSD",
    "public-domain": "Public-Domain",
}

_CLASSIFIER_MAP = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: GNU General Public License v2 (GPLv2)": "GPL-2.0-only",
    "License :: OSI Approved :: GNU General Public License v3 (GPLv3)": "GPL-3.0-only",
    "License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0-only",
    "License :: OSI Approved :: GNU Affero General Public License v3": "AGPL-3.0-only",
    "License :: OSI Approved :: The Unlicense (Unlicense)": "Unlicense",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
    "License :: Public Domain": "Public-Domain",
}

_SPDX_EXPR_TOKEN = re.compile(r"^[A-Za-z0-9.+-]+$")


class LicenseError(ValueError):
    """Raised for invalid package metadata, files or CLI input."""


# ---- license normalization ----------------------------------------------------

def _normalize_single(raw: str) -> Optional[str]:
    text = " ".join(raw.strip().split())
    if not text:
        return None
    low = text.lower()
    if low in ("unknown", "n/a", "none", "see license"):
        return None
    if low in _LICENSE_ALIASES:
        return _LICENSE_ALIASES[low]
    # Free-text / long license blobs: look for strong phrases first.
    if "permission is hereby granted, free of charge" in low:
        return "MIT"
    if "apache license" in low and "version 2.0" in low:
        return "Apache-2.0"
    if "gnu affero general public license" in low:
        return "AGPL-3.0-only"
    if "gnu lesser general public" in low:
        return "LGPL-3.0-only" if "3" in low else "LGPL-2.1-only"
    if "gnu general public license" in low:
        if "3" in low:
            return "GPL-3.0-only"
        if "2" in low:
            return "GPL-2.0-only"
    if "mozilla public license" in low and "2" in low:
        return "MPL-2.0"
    if "bsd" in low:
        if "2" in low:
            return "BSD-2-Clause"
        return "BSD-3-Clause"
    if "mit" in low and len(text) <= 40:
        return "MIT"
    if "isc" in low and len(text) <= 40:
        return "ISC"
    # Bare SPDX-ish identifier.
    if _SPDX_EXPR_TOKEN.match(text):
        return text
    return None


def normalize_license(raw: Any, classifiers: Sequence[str] = ()) -> str:
    """Normalize a license field/classifiers to an SPDX-style identifier."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            # SPDX expression: normalize each term, preserving OR/AND.
            parts = re.split(r"\s+(OR|AND)\s+", stripped)
            if len(parts) > 1:
                out = []
                ok = True
                for i, part in enumerate(parts):
                    if i % 2 == 1:
                        out.append(part)
                    else:
                        norm = _normalize_single(part.strip("()"))
                        if norm is None:
                            ok = False
                            break
                        out.append(norm)
                if ok:
                    return " ".join(out)
            single = _normalize_single(stripped)
            if single is not None:
                return single
    for cls in classifiers or ():
        if isinstance(cls, str) and cls in _CLASSIFIER_MAP:
            return _CLASSIFIER_MAP[cls]
    return "UNKNOWN"


def license_category(license_id: Any) -> str:
    """Bucket a normalized license id into a policy category."""
    if not isinstance(license_id, str) or not license_id.strip():
        return "unknown"
    text = license_id.strip()
    if text == "UNKNOWN" or "UNKNOWN" in text.split():
        return "unknown"
    # For expressions, OR permits choosing the least restrictive term.
    if " OR " in text:
        cats = [license_category(part.strip()) for part in text.split(" OR ")]
        for cat in ("public-domain", "permissive", "weak-copyleft", "other",
                    "copyleft", "network-copyleft", "unknown"):
            if cat in cats:
                return cat
        return "unknown"
    if " AND " in text:
        cats = [license_category(part.strip()) for part in text.split(" AND ")]
        for cat in ("network-copyleft", "copyleft", "unknown", "other",
                    "weak-copyleft", "permissive", "public-domain"):
            if cat in cats:
                return cat
        return "other"
    upper = text.upper()
    if "AGPL" in upper:
        return "network-copyleft"
    if "LGPL" in upper or "MPL" in upper or "EPL" in upper or "CDDL" in upper:
        return "weak-copyleft"
    if "GPL" in upper:
        return "copyleft"
    if upper in ("UNLICENSE", "PUBLIC-DOMAIN", "CC0-1.0"):
        return "public-domain"
    if upper in {x.upper() for x in DEFAULT_ALLOWED_LICENSES} - {"UNLICENSE", "PUBLIC-DOMAIN"}:
        return "permissive"
    if upper.startswith(("MIT", "APACHE", "BSD", "ISC", "PSF", "ZLIB", "0BSD", "PYTHON")):
        return "permissive"
    return "other"


# ---- package discovery ---------------------------------------------------------

@dataclass(frozen=True)
class PackageInfo:
    name: str
    version: str
    license: str
    homepage: Optional[str] = None
    author: Optional[str] = None
    purpose: Optional[str] = None
    license_text: Optional[str] = None
    source: str = "PyPI"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise LicenseError("package name must be a non-empty string")
        if not isinstance(self.version, str):
            raise LicenseError("package version must be a string")

    @property
    def category(self) -> str:
        return license_category(self.license)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "license": self.license,
            "category": self.category,
            "homepage": self.homepage,
            "author": self.author,
            "purpose": self.purpose,
            "license_text": self.license_text,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PackageInfo":
        if not isinstance(data, Mapping):
            raise LicenseError("package entry must be a mapping")
        return cls(
            name=str(data.get("name", "")),
            version=str(data.get("version", "")),
            license=normalize_license(data.get("license")),
            homepage=data.get("homepage"),
            author=data.get("author"),
            purpose=data.get("purpose"),
            license_text=data.get("license_text"),
            source=data.get("source", "PyPI"),
        )


def _meta_get_all(metadata: Any, key: str) -> list[str]:
    if metadata is None:
        return []
    get_all = getattr(metadata, "get_all", None)
    if callable(get_all):
        vals = get_all(key)
        return list(vals) if vals else []
    value = metadata.get(key) if hasattr(metadata, "get") else None
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [str(value)]


def _meta_get(metadata: Any, key: str, default: Any = None) -> Any:
    if metadata is None:
        return default
    if hasattr(metadata, "get"):
        val = metadata.get(key)
        return default if val is None else val
    return default


def from_distribution(dist: Any) -> PackageInfo:
    """Build PackageInfo from an importlib.metadata distribution or stand-in."""
    metadata = getattr(dist, "metadata", None)
    if metadata is None:
        raise LicenseError("distribution has no metadata")
    name = _meta_get(metadata, "Name") or _meta_get(metadata, "name")
    if not name:
        raise LicenseError("distribution metadata has no Name")
    version = getattr(dist, "version", None) or _meta_get(metadata, "Version") or "0.0.0"
    classifiers = _meta_get_all(metadata, "Classifier")
    raw_license = _meta_get(metadata, "License-Expression") or _meta_get(metadata, "License") or ""
    license_id = normalize_license(raw_license, classifiers)
    homepage = _meta_get(metadata, "Home-page") or _meta_get(metadata, "Home-Page")
    if not homepage:
        for url in _meta_get_all(metadata, "Project-URL"):
            parts = str(url).split(",", 1)
            if len(parts) == 2 and parts[0].strip().lower() in ("homepage", "home", "repository", "source"):
                homepage = parts[1].strip()
                break
    author = _meta_get(metadata, "Author")
    summary = _meta_get(metadata, "Summary")
    return PackageInfo(
        name=str(name),
        version=str(version),
        license=license_id,
        homepage=str(homepage) if homepage else None,
        author=str(author) if author else None,
        purpose=str(summary) if summary else None,
    )


def collect_environment_dependencies(names: Optional[Sequence[str]] = None, *,
                                     strict: bool = True) -> list[PackageInfo]:
    """Read installed distribution metadata (optionally limited to ``names``)."""
    packages: list[PackageInfo] = []
    if names is not None:
        seen: set[str] = set()
        for requested in names:
            if not isinstance(requested, str) or not requested.strip():
                raise LicenseError("dependency names must be non-empty strings")
            key = requested.strip().lower().replace("_", "-")
            if key in seen:
                continue
            seen.add(key)
            try:
                dist = md.distribution(requested)
            except md.PackageNotFoundError as exc:
                if strict:
                    raise LicenseError(f"distribution not installed: {requested}") from exc
                continue
            info = from_distribution(dist)
            packages.append(info)
    else:
        for dist in md.distributions():
            try:
                info = from_distribution(dist)
            except LicenseError:
                continue
            packages.append(info)
            if len(packages) >= 2000:   # safety valve
                break
    # Deduplicate by normalized name/version, deterministic order.
    uniq: dict[tuple[str, str], PackageInfo] = {}
    for p in packages:
        uniq.setdefault((p.name.lower(), p.version), p)
    return sorted(uniq.values(), key=lambda p: (p.name.lower(), p.version))


# ---- import scanning -----------------------------------------------------------

def find_imports(paths: Sequence[str | Path]) -> list[str]:
    """Return sorted top-level modules imported by Python files under ``paths``."""
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
        elif p.is_file() and p.suffix == ".py":
            files.append(p)
        elif not p.exists():
            raise LicenseError(f"path not found: {p}")
    modules: set[str] = set()
    for f in files:
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    modules.add(node.module.split(".")[0])
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)
    return sorted(m for m in modules if m not in stdlib and m != "__future__")


def resolve_imports(modules: Iterable[str], *,
                    resolver: Optional[Mapping[str, Any]] = None) -> dict[str, list[str]]:
    """Map imported modules to distribution names.

    ``resolver`` maps top-level module -> distribution name (or list/None). When
    omitted, ``importlib.metadata.packages_distributions()`` is used.
    Returns {distribution: sorted modules}; unknown/local modules are skipped.
    """
    if resolver is None:
        resolver = {}
        for mod, dists in md.packages_distributions().items():
            if dists:
                resolver[mod] = dists
    result: dict[str, set[str]] = {}
    for mod in modules:
        if mod not in resolver:
            continue
        target = resolver[mod]
        if target is None:
            continue
        if isinstance(target, str):
            dists = [target]
        elif isinstance(target, (list, tuple)):
            dists = [str(t) for t in target if t]
        else:
            continue
        for dist in dists:
            result.setdefault(dist, set()).add(mod)
    return {dist: sorted(mods) for dist, mods in sorted(result.items(), key=lambda kv: kv[0].lower())}


# ---- policy ---------------------------------------------------------------------

@dataclass
class LicensePolicy:
    allow: set[str] = field(default_factory=lambda: set(DEFAULT_ALLOWED_LICENSES))
    deny: set[str] = field(default_factory=set)
    allowed_categories: set[str] = field(
        default_factory=lambda: {"permissive", "public-domain", "weak-copyleft"})
    allow_unknown: bool = False

    def __post_init__(self) -> None:
        self.allow = {str(x) for x in self.allow}
        self.deny = {str(x) for x in self.deny}
        self.allowed_categories = {str(x) for x in self.allowed_categories}


@dataclass
class PolicyResult:
    allowed: list[tuple[str, str]] = field(default_factory=list)
    denied: list[tuple[str, str]] = field(default_factory=list)
    unknown: list[tuple[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.denied and not self.unknown

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "allowed": [{"name": n, "license": l} for n, l in self.allowed],
            "denied": [{"name": n, "license": l} for n, l in self.denied],
            "unknown": [{"name": n, "license": l} for n, l in self.unknown],
        }


def _expr_allowed(license_id: str, policy: LicensePolicy) -> bool:
    text = license_id.strip()
    if " OR " in text:
        return any(_expr_allowed(part.strip(), policy) for part in text.split(" OR "))
    if " AND " in text:
        return all(_expr_allowed(part.strip(), policy) for part in text.split(" AND "))
    if text in policy.deny:
        return False
    if text in policy.allow:
        return True
    return license_category(text) in policy.allowed_categories


def check_policy(packages: Sequence[PackageInfo],
                 policy: Optional[LicensePolicy] = None) -> PolicyResult:
    pol = policy if policy is not None else LicensePolicy()
    result = PolicyResult()
    for p in packages:
        lic = p.license
        cat = license_category(lic)
        explicit_deny = any(term in pol.deny for term in re.split(r"\s+(?:OR|AND)\s+", lic))
        if explicit_deny:
            result.denied.append((p.name, lic))
        elif lic == "UNKNOWN" or cat == "unknown":
            if pol.allow_unknown:
                result.allowed.append((p.name, lic))
            else:
                result.unknown.append((p.name, lic))
        elif _expr_allowed(lic, pol):
            result.allowed.append((p.name, lic))
        else:
            result.denied.append((p.name, lic))
    return result


# ---- notices generation ---------------------------------------------------------

def _md_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def generate_notices(packages: Sequence[PackageInfo], *,
                     project_name: str = "Whisper Lang",
                     project_version: str = "2.0.0",
                     include_license_text: bool = True,
                     policy: Optional[LicensePolicy] = None,
                     generated_at: Optional[str] = None) -> str:
    """Render deterministic Markdown third-party notices."""
    if not isinstance(project_name, str) or not project_name.strip():
        raise LicenseError("project_name must be non-empty")
    ordered = sorted(packages, key=lambda p: (p.name.lower(), p.version))
    lines = [
        f"# Third-Party Notices — {project_name} {project_version}",
        "",
        "Generated by `wh_licenses`.",
    ]
    if generated_at:
        lines.append("")
        lines.append(f"Generated: {generated_at}")
    lines += ["", "## Summary", ""]
    if not ordered:
        lines.append("No third-party dependencies.")
        lines.append("")
    else:
        lines += [
            "| Package | Version | License | Category | Source | Homepage |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for p in ordered:
            lines.append(
                f"| `{_md_escape(p.name)}` | {_md_escape(p.version)} | "
                f"{_md_escape(p.license)} | {p.category} | {_md_escape(p.source)} | "
                f"{_md_escape(p.homepage or '')} |")
        lines.append("")

    unknown = [p for p in ordered if p.category == "unknown"]
    if unknown:
        lines += ["## Unknown Licenses Requiring Review", ""]
        for p in unknown:
            lines.append(f"- `{p.name}` {p.version}: license could not be classified")
        lines.append("")

    if policy is not None:
        result = check_policy(ordered, policy)
        lines += ["## Policy Check", ""]
        if result.ok:
            lines.append(f"PASS — {len(result.allowed)} package(s) allowed.")
        else:
            lines.append("FAIL")
            for name, lic in result.denied:
                lines.append(f"- denied: `{name}` ({lic})")
            for name, lic in result.unknown:
                lines.append(f"- unknown: `{name}` ({lic})")
        lines.append("")

    if ordered and include_license_text:
        lines += ["## License Texts", ""]
        for p in ordered:
            lines.append(f"### {p.name} {p.version} — {p.license}")
            lines.append("")
            meta_bits = []
            if p.author:
                meta_bits.append(f"Author: {p.author}")
            if p.homepage:
                meta_bits.append(f"Homepage: {p.homepage}")
            if p.purpose:
                meta_bits.append(f"Purpose: {p.purpose}")
            if meta_bits:
                lines.append("; ".join(meta_bits))
                lines.append("")
            if p.license_text:
                lines.append("```")
                lines.append(p.license_text.rstrip())
                lines.append("```")
            elif p.homepage:
                lines.append("License text not bundled; see homepage.")
            else:
                lines.append("License text not bundled.")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_notices(text: str, path: str | Path) -> Path:
    p = Path(path)
    p.write_text(text, encoding="utf-8", newline="\n")
    return p


def packages_to_json(packages: Sequence[PackageInfo], indent: int = 2) -> str:
    return json.dumps([p.to_dict() for p in packages], indent=indent)


# ---- CLI ------------------------------------------------------------------------

def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_101_wh_licenses.py")
    if suite.countTestCases() == 0:
        print("no wh licenses tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": dependency license and THIRD_PARTY_NOTICES generator verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="wh_licenses",
        description="Automatic dependency license & THIRD_PARTY_NOTICES generator")
    parser.add_argument("--names", nargs="*", default=None,
                        help="only these installed distribution names")
    parser.add_argument("--scan", nargs="*", default=None,
                        help="Python files/directories to scan for imports")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--notices-out", default=None)
    parser.add_argument("--check", action="store_true",
                        help="fail if the license policy rejects a dependency")
    parser.add_argument("--project-name", default="Whisper Lang")
    parser.add_argument("--project-version", default="2.0.0")
    args = parser.parse_args(args_list)

    try:
        names = args.names
        if args.scan:
            modules = find_imports(args.scan)
            resolved = resolve_imports(modules)
            names = list(resolved.keys())
            if args.names:
                wanted = {n.lower() for n in args.names}
                names = [n for n in names if n.lower() in wanted]
        packages = collect_environment_dependencies(names)
    except LicenseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    policy = LicensePolicy()
    result = check_policy(packages, policy)
    notices = generate_notices(packages, project_name=args.project_name,
                               project_version=args.project_version,
                               policy=policy)
    if args.notices_out:
        try:
            write_notices(notices, args.notices_out)
        except OSError as exc:
            print(f"error: cannot write {args.notices_out}: {exc}", file=sys.stderr)
            return 2
    if args.json:
        print(json.dumps({"packages": [p.to_dict() for p in packages],
                          "policy": result.as_dict()}, indent=2))
    elif not args.notices_out:
        print(notices, end="")
    if args.check and not result.ok:
        for name, lic in result.denied:
            print(f"policy denied: {name} ({lic})", file=sys.stderr)
        for name, lic in result.unknown:
            print(f"policy unknown: {name} ({lic})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
