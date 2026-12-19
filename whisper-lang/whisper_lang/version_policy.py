"""Language version, edition & experimental feature-flag policy for Whisper (WHISP-004).

Every ``.wh`` program (and every ``whisper.toml`` manifest) can say *which edition of the language it
is written in*, *which toolchain versions it accepts* and *which experimental features it opts into*.
This module parses and checks that policy before any lexing or parsing happens, and explains every
problem with a coded, span-aware diagnostic - nothing is guessed, clamped or silently ignored.

Source directives (``#!`` header comments - ordinary comments to the lexer, so no grammar support is
needed and the file stays valid ``.wh`` for older tools)::

    #! edition 2026
    #! whisper >=0.1, <0.3
    #! feature wasm_target, const_fn

They must appear in the file header (only blank lines and ``#`` comments may precede them). The same
three keys can be supplied from a manifest mapping with :func:`check_mapping`.

Diagnostic codes
----------------
=======  ========  ==============================================================
WH0001   error     malformed edition value
WH0002   error     edition is newer than this toolchain supports
WH0003   error     edition is older than / not among the supported editions
WH0010   error     unknown feature flag (with a did-you-mean hint)
WH0011   error     experimental feature requires the nightly channel
WH0012   warning   feature is already stable - the flag is no longer needed
WH0013   warning   feature is deprecated
WH0014   error     feature was removed
WH0015   warning   feature flag listed twice
WH0016   error     feature needs a newer edition than the one in use
WH0017   error     malformed feature name
WH0018   error     feature needs a newer toolchain than this one
WH0020   error     toolchain version does not satisfy the program's ``whisper`` requirement
WH0021   error     malformed version or version requirement
WH0030   error     policy directive after the file header / unknown or duplicate directive
=======  ========  ==============================================================

Pass token for the self-check: ``WHISP-004 PASS``.
"""
from __future__ import annotations

import difflib
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from whisper_lang import __version__ as TOOLCHAIN_VERSION

__all__ = [
    "Version", "VersionReq", "Diagnostic", "Feature", "EditionInfo", "Registry", "DEFAULT_REGISTRY",
    "PolicyResult", "PolicyError", "VersionError", "check_policy", "check_mapping", "require_policy",
    "parse_directives", "CHANNELS", "main",
]

PASS_TOKEN = "WHISP-004 PASS"
CHANNELS = ("stable", "nightly")
ERROR, WARNING = "error", "warning"
_NUM = r"(?:0|[1-9][0-9]{0,8})"
_VERSION_RE = re.compile(rf"^({_NUM})\.({_NUM})\.({_NUM})(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")
_PARTIAL_RE = re.compile(rf"^({_NUM})(?:\.({_NUM}))?(?:\.({_NUM}))?(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")
_FEATURE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_EDITION_RE = re.compile(r"^(?:edition)?\s*([0-9]{4})$")


class VersionError(ValueError):
    """A version or requirement string is malformed."""


# --------------------------------------------------------------------------- versions
@dataclass(frozen=True)
class Version:
    """A SemVer ``major.minor.patch[-pre.release]`` version with SemVer ordering."""

    major: int
    minor: int
    patch: int
    pre: tuple = ()

    @classmethod
    def parse(cls, text: Any) -> "Version":
        if not isinstance(text, str):
            raise VersionError(f"version must be a string, got {type(text).__name__}")
        m = _VERSION_RE.match(text.strip())
        if not m:
            raise VersionError(f"{text!r} is not a valid version (expected MAJOR.MINOR.PATCH[-pre], no leading zeros)")
        pre = tuple(m.group(4).split(".")) if m.group(4) else ()
        for ident in pre:
            if ident.isdigit() and len(ident) > 1 and ident[0] == "0":
                raise VersionError(f"{text!r}: numeric pre-release identifier {ident!r} has a leading zero")
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)), pre)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.pre)

    def core(self) -> tuple:
        return (self.major, self.minor, self.patch)

    def _key(self) -> tuple:
        # A release outranks any of its pre-releases; identifiers: numeric < alphanumeric, numeric by value.
        pre = tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in self.pre)
        return (self.core(), 1 if not self.pre else 0, pre)

    def __lt__(self, other: "Version") -> bool:
        return self._key() < other._key()

    def __le__(self, other: "Version") -> bool:
        return self._key() <= other._key()

    def __gt__(self, other: "Version") -> bool:
        return self._key() > other._key()

    def __ge__(self, other: "Version") -> bool:
        return self._key() >= other._key()

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        return base + ("-" + ".".join(self.pre) if self.pre else "")


@dataclass(frozen=True)
class _Comparator:
    op: str           # one of = > >= < <=
    version: Version
    explicit_pre: bool


class VersionReq:
    """A comma-separated AND of comparators: ``=`` ``>`` ``>=`` ``<`` ``<=`` ``^`` ``~`` and ``*``.

    A bare version (``0.1`` / ``0.1.0``) means caret. As in Cargo, a pre-release version only matches a
    requirement that itself names a pre-release of the same ``major.minor.patch``.
    """

    def __init__(self, text: str):
        if not isinstance(text, str) or not text.strip():
            raise VersionError("a version requirement must be a non-empty string")
        self.text = text.strip()
        self.comparators: list = []
        for part in self.text.split(","):
            self.comparators.extend(self._parse_part(part.strip()))

    @staticmethod
    def _bump(v: Version, level: str) -> Version:
        if level == "major":
            return Version(v.major + 1, 0, 0)
        if level == "minor":
            return Version(v.major, v.minor + 1, 0)
        return Version(v.major, v.minor, v.patch + 1)

    def _parse_part(self, part: str) -> list:
        if not part:
            raise VersionError(f"empty comparator in requirement {self.text!r}")
        if part == "*":
            return []
        m = re.match(r"^(>=|<=|=|>|<|\^|~)?\s*(.+)$", part)
        op, rest = (m.group(1) or "^"), m.group(2).strip()
        pm = _PARTIAL_RE.match(rest)
        if not pm:
            raise VersionError(f"{part!r} in requirement {self.text!r} is not a valid version comparator")
        major = int(pm.group(1))
        minor = int(pm.group(2)) if pm.group(2) is not None else None
        patch = int(pm.group(3)) if pm.group(3) is not None else None
        pre = tuple(pm.group(4).split(".")) if pm.group(4) else ()
        base = Version(major, minor or 0, patch or 0, pre)
        explicit = bool(pre)
        if op in ("=", ">", ">=", "<", "<=") and (minor is None or patch is None) and op != "=":
            # '>=0.1' means '>=0.1.0'; '>0.1' means '>=0.2.0' (everything in 0.1.x is not greater)
            if op == ">":
                return [_Comparator(">=", self._bump(base, "minor" if minor is not None else "major"), False)]
            if op == "<=":
                return [_Comparator("<", self._bump(base, "minor" if minor is not None else "major"), False)]
            return [_Comparator(op, base, explicit)]
        if op == "=":
            if minor is None:
                return [_Comparator(">=", base, False), _Comparator("<", self._bump(base, "major"), False)]
            if patch is None:
                return [_Comparator(">=", base, False), _Comparator("<", self._bump(base, "minor"), False)]
            return [_Comparator("=", base, explicit)]
        if op in (">", ">=", "<", "<="):
            return [_Comparator(op, base, explicit)]
        if op == "~":
            upper = self._bump(base, "major" if minor is None else "minor")
            return [_Comparator(">=", base, explicit), _Comparator("<", upper, False)]
        # caret
        if major > 0 or minor is None:
            upper = self._bump(base, "major")
        elif minor > 0 or patch is None:
            upper = self._bump(base, "minor")
        else:
            upper = self._bump(base, "patch")
        return [_Comparator(">=", base, explicit), _Comparator("<", upper, False)]

    def matches(self, version: Version) -> bool:
        if version.is_prerelease and not any(c.explicit_pre and c.version.core() == version.core()
                                             for c in self.comparators):
            return False
        for c in self.comparators:
            ok = {"=": version._key() == c.version._key(),
                  ">": version > c.version, ">=": version >= c.version,
                  "<": version < c.version, "<=": version <= c.version}[c.op]
            if not ok:
                return False
        return True

    def __str__(self) -> str:
        return self.text


# --------------------------------------------------------------------------- diagnostics
@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: str
    message: str
    hint: Optional[str] = None
    line: Optional[int] = None       # 1-based; None when the policy came from a manifest mapping
    column: Optional[int] = None     # 1-based
    length: int = 0

    def render(self, path: str = "<input>") -> str:
        where = f"{path}:{self.line}:{self.column}: " if self.line is not None else f"{path}: "
        text = f"{where}{self.severity}[{self.code}]: {self.message}"
        return text + (f"\n  = help: {self.hint}" if self.hint else "")

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity, "message": self.message, "hint": self.hint,
                "line": self.line, "column": self.column, "length": self.length}


# --------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Feature:
    name: str
    status: str                      # experimental | stable | deprecated | removed
    since: str = "0.1.0"             # first toolchain that knows the feature
    description: str = ""
    edition_min: Optional[int] = None
    stable_in: Optional[str] = None  # toolchain version where it graduated
    replacement: Optional[str] = None
    removed_in: Optional[str] = None


@dataclass(frozen=True)
class EditionInfo:
    year: int
    min_toolchain: str = "0.1.0"


class Registry:
    """The features and editions a toolchain knows about. Injectable so tests can model future releases."""

    def __init__(self, features: Iterable[Feature], editions: Iterable[EditionInfo]):
        self.features = {}
        for f in features:
            if f.status not in ("experimental", "stable", "deprecated", "removed"):
                raise ValueError(f"feature {f.name!r}: bad status {f.status!r}")
            if not _FEATURE_RE.match(f.name):
                raise ValueError(f"bad feature name {f.name!r}")
            if f.name in self.features:
                raise ValueError(f"duplicate feature {f.name!r}")
            Version.parse(f.since)
            self.features[f.name] = f
        self.editions = {e.year: e for e in editions}
        if not self.editions:
            raise ValueError("a registry needs at least one edition")

    @property
    def supported_years(self) -> list:
        return sorted(self.editions)

    @property
    def latest_edition(self) -> int:
        return max(self.editions)


DEFAULT_REGISTRY = Registry(
    features=[
        Feature("pyimport", "stable", "0.1.0", "Call Python modules directly with `pyimport`."),
        Feature("generics", "stable", "0.1.0", "Generic functions, structs and enums."),
        Feature("traits", "stable", "0.1.0", "Traits and trait-bounded generics."),
        Feature("async_await", "stable", "0.1.0", "Structured async/await with channels."),
        Feature("wasm_target", "experimental", "0.1.0", "Compile a subset of Whisper to WebAssembly."),
        Feature("const_fn", "experimental", "0.1.0", "Functions callable in constant expressions."),
        Feature("try_blocks", "experimental", "0.1.0", "`try { ... }` blocks that scope the `?` operator."),
        Feature("never_type", "experimental", "0.1.0", "The `!` type for diverging expressions."),
        Feature("implicit_move", "deprecated", "0.1.0", "Moves without the `move` keyword.", replacement="move"),
        Feature("ambient_authority", "removed", "0.1.0", "Unrestricted filesystem access.", removed_in="0.1.0",
                replacement="explicit capability arguments"),
    ],
    editions=[EditionInfo(2026, "0.1.0")],
)


# --------------------------------------------------------------------------- result
@dataclass
class PolicyResult:
    edition: int
    edition_source: str                 # "declared" | "default"
    features: tuple                     # enabled feature names, declaration order, deduplicated
    requirement: Optional[str]
    channel: str
    toolchain: str
    diagnostics: list = field(default_factory=list)

    @property
    def errors(self) -> list:
        return [d for d in self.diagnostics if d.severity == ERROR]

    @property
    def warnings(self) -> list:
        return [d for d in self.diagnostics if d.severity == WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self, path: str = "<input>") -> str:
        return "\n".join(d.render(path) for d in self.diagnostics)

    def has(self, code: str) -> bool:
        return any(d.code == code for d in self.diagnostics)


class PolicyError(ValueError):
    """Raised by :func:`require_policy` when the policy has errors."""

    code = "INVALID_LANGUAGE_POLICY"

    def __init__(self, result: PolicyResult, path: str = "<input>"):
        self.result = result
        super().__init__("\n".join(d.render(path) for d in result.errors))


# --------------------------------------------------------------------------- directives
@dataclass(frozen=True)
class _Directive:
    key: str
    value: str
    line: int
    column: int
    length: int


def parse_directives(source: str) -> tuple:
    """Extract ``#!`` directives from a source header -> ``(directives, diagnostics)``."""
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    found: list = []
    diags: list = []
    in_header = True
    for lineno, raw in enumerate(source.splitlines(), start=1):
        stripped = raw.strip()
        if stripped.startswith("#!"):
            body = stripped[2:].strip()
            col = raw.index("#!") + 1
            key, _, value = body.partition(" ")
            key, value = key.strip(), value.strip()
            if not in_header:
                diags.append(Diagnostic("WH0030", ERROR, f"`#! {key}` directive must appear in the file header, before any code",
                                        "move it above the first statement", lineno, col, len(stripped)))
            elif key not in ("edition", "whisper", "feature"):
                diags.append(Diagnostic("WH0030", ERROR, f"unknown policy directive `#! {key}`",
                                        _suggest(key, ("edition", "whisper", "feature"), "directive"), lineno, col,
                                        len(stripped)))
            elif not value:
                diags.append(Diagnostic("WH0030", ERROR, f"`#! {key}` needs a value", None, lineno, col, len(stripped)))
            elif key != "feature" and any(d.key == key for d in found):
                diags.append(Diagnostic("WH0030", ERROR, f"duplicate `#! {key}` directive", "keep only one", lineno, col,
                                        len(stripped)))
            else:
                found.append(_Directive(key, value, lineno, col, len(stripped)))
        elif stripped and not stripped.startswith("#"):
            in_header = False
    return found, diags


def _suggest(name: str, candidates: Sequence[str], what: str) -> Optional[str]:
    close = difflib.get_close_matches(name, list(candidates), n=1, cutoff=0.6)
    return f"did you mean `{close[0]}`?" if close else f"known {what}s: {', '.join(sorted(candidates))}"


# --------------------------------------------------------------------------- checking
def _check_edition(value: Any, registry: Registry, toolchain: Version, pos: tuple) -> tuple:
    line, col, length = pos
    diags: list = []
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None, [Diagnostic("WH0001", ERROR, f"edition must be a year like 2026, got {value!r}", None, line, col, length)]
    m = _EDITION_RE.match(str(value).strip())
    if not m:
        return None, [Diagnostic("WH0001", ERROR, f"`{value}` is not a valid edition (expected a four-digit year such as 2026)",
                                 f"supported editions: {', '.join(map(str, registry.supported_years))}", line, col, length)]
    year = int(m.group(1))
    info = registry.editions.get(year)
    if info is None:
        if year > registry.latest_edition:
            diags.append(Diagnostic("WH0002", ERROR, f"edition {year} is newer than this toolchain supports (whisper {toolchain})",
                                    f"upgrade whisper, or use one of: {', '.join(map(str, registry.supported_years))}",
                                    line, col, length))
        else:
            diags.append(Diagnostic("WH0003", ERROR, f"edition {year} is not a supported edition",
                                    f"supported editions: {', '.join(map(str, registry.supported_years))}", line, col, length))
        return None, diags
    if Version.parse(info.min_toolchain) > toolchain:
        diags.append(Diagnostic("WH0002", ERROR, f"edition {year} needs whisper >= {info.min_toolchain} (this is {toolchain})",
                                "upgrade whisper", line, col, length))
        return None, diags
    return year, diags


def _check_requirement(value: Any, toolchain: Version, pos: tuple) -> tuple:
    line, col, length = pos
    try:
        req = VersionReq(value) if isinstance(value, str) else None
        if req is None:
            raise VersionError(f"requirement must be a string, got {type(value).__name__}")
    except VersionError as exc:
        return None, [Diagnostic("WH0021", ERROR, str(exc), 'write it like ">=0.1" or "^0.1.0"', line, col, length)]
    if not req.matches(toolchain):
        return req, [Diagnostic("WH0020", ERROR, f"this program requires whisper {req}, but the toolchain is {toolchain}",
                                "install a matching toolchain or relax the `whisper` requirement", line, col, length)]
    return req, []


def _check_features(names: Sequence[tuple], edition: int, registry: Registry, toolchain: Version,
                    channel: str) -> tuple:
    enabled: list = []
    diags: list = []
    seen: set = set()
    for name, line, col, length in names:
        if not isinstance(name, str) or not _FEATURE_RE.match(name):
            diags.append(Diagnostic("WH0017", ERROR, f"`{name}` is not a valid feature name",
                                    "feature names are lowercase letters, digits and underscores", line, col, length))
            continue
        if name in seen:
            diags.append(Diagnostic("WH0015", WARNING, f"feature `{name}` is listed more than once", "remove the duplicate",
                                    line, col, length))
            continue
        seen.add(name)
        feat = registry.features.get(name)
        if feat is None:
            diags.append(Diagnostic("WH0010", ERROR, f"unknown feature `{name}`", _suggest(name, registry.features, "feature"),
                                    line, col, length))
            continue
        if Version.parse(feat.since) > toolchain:
            diags.append(Diagnostic("WH0018", ERROR, f"feature `{name}` needs whisper >= {feat.since} (this is {toolchain})",
                                    "upgrade whisper", line, col, length))
            continue
        if feat.edition_min is not None and edition < feat.edition_min:
            diags.append(Diagnostic("WH0016", ERROR, f"feature `{name}` needs edition {feat.edition_min} or later (using {edition})",
                                    f"set `#! edition {feat.edition_min}`", line, col, length))
            continue
        if feat.status == "removed":
            gone = f" in whisper {feat.removed_in}" if feat.removed_in else ""
            diags.append(Diagnostic("WH0014", ERROR, f"feature `{name}` was removed{gone}",
                                    f"use {feat.replacement}" if feat.replacement else None, line, col, length))
            continue
        if feat.status == "experimental" and channel != "nightly":
            diags.append(Diagnostic("WH0011", ERROR, f"experimental feature `{name}` requires the nightly channel",
                                    "run with --channel nightly (or set WHISPER_CHANNEL=nightly)", line, col, length))
            continue
        if feat.status == "stable":
            since = f" since whisper {feat.stable_in}" if feat.stable_in else ""
            diags.append(Diagnostic("WH0012", WARNING, f"feature `{name}` is stable{since}; the flag is no longer needed",
                                    "remove it", line, col, length))
        elif feat.status == "deprecated":
            diags.append(Diagnostic("WH0013", WARNING, f"feature `{name}` is deprecated",
                                    f"use {feat.replacement} instead" if feat.replacement else None, line, col, length))
        enabled.append(name)
    return tuple(enabled), diags


def _evaluate(edition_item: Optional[tuple], req_item: Optional[tuple], feature_items: list, channel: str,
              toolchain: str, registry: Registry, pre_diags: list) -> PolicyResult:
    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}, got {channel!r}")
    tool = Version.parse(toolchain)
    diags = list(pre_diags)
    if edition_item is not None:
        value, pos = edition_item
        year, d = _check_edition(value, registry, tool, pos)
        diags.extend(d)
        source = "declared"
    else:
        year, source = None, "default"
    effective = year if year is not None else registry.latest_edition
    req = None
    if req_item is not None:
        req, d = _check_requirement(req_item[0], tool, req_item[1])
        diags.extend(d)
    features, d = _check_features(feature_items, effective, registry, tool, channel)
    diags.extend(d)
    diags.sort(key=lambda x: (x.line is None, x.line or 0, x.column or 0, x.code))
    return PolicyResult(edition=effective, edition_source=source, features=features,
                        requirement=str(req) if req else None, channel=channel, toolchain=toolchain, diagnostics=diags)


def check_policy(source: str, *, channel: str = "stable", toolchain: str = TOOLCHAIN_VERSION,
                 registry: Registry = DEFAULT_REGISTRY) -> PolicyResult:
    """Parse and check the ``#!`` policy header of ``source``."""
    directives, pre = parse_directives(source)
    edition_item = req_item = None
    feature_items: list = []
    for d in directives:
        pos = (d.line, d.column, d.length)
        if d.key == "edition":
            edition_item = (d.value, pos)
        elif d.key == "whisper":
            req_item = (d.value, pos)
        else:
            value_col = d.column + d.length - len(d.value)       # 1-based column where the value text starts
            offset = 0
            for piece in d.value.split(","):
                name = piece.strip()
                col = value_col + offset + (len(piece) - len(piece.lstrip()))
                if name:
                    feature_items.append((name, d.line, col, len(name)))
                else:
                    pre.append(Diagnostic("WH0017", ERROR, "empty feature name in list", "remove the stray comma",
                                          d.line, value_col + offset, max(1, len(piece))))
                offset += len(piece) + 1
    return _evaluate(edition_item, req_item, feature_items, channel, toolchain, registry, pre)


def check_mapping(manifest: Mapping[str, Any], *, channel: Optional[str] = None, toolchain: str = TOOLCHAIN_VERSION,
                  registry: Registry = DEFAULT_REGISTRY) -> PolicyResult:
    """Check manifest-style policy: ``{"edition": 2026, "whisper": ">=0.1", "features": [...], "channel": "nightly"}``."""
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest must be a mapping")
    pre: list = []
    known = {"edition", "whisper", "features", "channel"}
    for key in sorted(set(manifest) - known):
        pre.append(Diagnostic("WH0030", ERROR, f"unknown manifest key `{key}`", _suggest(str(key), sorted(known), "key")))
    chan = channel if channel is not None else manifest.get("channel", "stable")
    features = manifest.get("features", [])
    if isinstance(features, str) or not isinstance(features, Sequence):
        pre.append(Diagnostic("WH0017", ERROR, "`features` must be a list of feature names"))
        features = []
    items = [(f, None, None, 0) for f in features]
    edition_item = (manifest["edition"], (None, None, 0)) if "edition" in manifest else None
    req_item = (manifest["whisper"], (None, None, 0)) if "whisper" in manifest else None
    return _evaluate(edition_item, req_item, items, chan, toolchain, registry, pre)


def require_policy(source: str, *, path: str = "<input>", **kwargs: Any) -> PolicyResult:
    """:func:`check_policy` that raises :class:`PolicyError` when there are errors."""
    result = check_policy(source, **kwargs)
    if not result.ok:
        raise PolicyError(result, path)
    return result


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[list] = None) -> int:
    """``python -m whisper_lang.version_policy [--channel stable|nightly] [FILE.wh]``; no file runs a self-check."""
    argv = list(sys.argv[1:] if argv is None else argv)
    channel = "stable"
    if "--channel" in argv:
        i = argv.index("--channel")
        if i + 1 >= len(argv):
            print("--channel needs a value", file=sys.stderr)
            return 2
        channel = argv[i + 1]
        del argv[i:i + 2]
        if channel not in CHANNELS:
            print(f"channel must be one of {CHANNELS}", file=sys.stderr)
            return 2
    if argv:
        if len(argv) != 1:
            print("usage: python -m whisper_lang.version_policy [--channel stable|nightly] [FILE.wh]", file=sys.stderr)
            return 2
        with open(argv[0], encoding="utf-8") as fh:
            result = check_policy(fh.read(), channel=channel)
        if result.diagnostics:
            print(result.render(argv[0]), file=sys.stderr)
        print(f"edition {result.edition} ({result.edition_source}); features: {', '.join(result.features) or 'none'}")
        return 0 if result.ok else 1
    good = check_policy("#! edition 2026\n#! whisper >=0.1\n#! feature wasm_target\nlet x = 1\n", channel="nightly")
    bad = check_policy("#! edition 2099\n#! feature wasm_targt\n")
    if good.ok and not good.diagnostics and not bad.ok and bad.has("WH0002") and bad.has("WH0010"):
        print(PASS_TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
