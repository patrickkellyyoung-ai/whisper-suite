"""`wh add` / `wh update` semantic-version SAT dependency resolver (WHISP2-127).

Whisper Lang v2.0 ecosystem tooling. A self-contained package resolver:

  * ``Version`` — strict Semantic Versioning 2.0.0 with prerelease ordering.
  * ``Constraint`` — parses npm-style requirement strings (``>=1.0, <2.0``,
    caret ``^``, tilde ``~``, x-ranges ``1.2.x``, hyphen ranges
    ``1.2.3 - 2.3.4``, wildcards) and matches versions.
  * ``PackageSpec`` / ``Registry`` — in-memory (or JSON-loaded) package index
    with dependency metadata.
  * ``Resolver`` — backtracking constraint-propagation search (DPLL-style)
    that selects one version per package satisfying root and transitive
    constraints, preferring highest versions (or explicit ``prefer`` pins).
  * ``Conflict`` / ``ResolutionError`` — structured conflict explanations
    naming the unsatisfiable package, each requester's requirement and the
    available versions.
  * ``install_order`` — deterministic dependency-first topological install plan
    (cycle safe).
  * CLI matching ``wh add`` semantics::

      python sat_resolver.py --registry FILE --root "a@^1.0" "b>=2" [--json]

Exit codes: 0 resolved, 1 unsatisfiable (conflict reported on stderr),
2 input/parse error. No arguments runs the bundled unittest suite and prints
``WHISP2_127_OK``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from functools import total_ordering
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

PASS_TOKEN = "WHISP2_127_OK"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VERSION_RE = re.compile(
    r"^(?:v)?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$")
_PARTIAL_RE = re.compile(
    r"^(?:v)?(\d+|[xX*])(?:\.(\d+|[xX*]))?(?:\.(\d+|[xX*]))?"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")
_OP_RE = re.compile(r"^(>=|<=|==|>|<|=|\^|~)?\s*(.*)$")


class ResolverError(ValueError):
    """Base error for invalid versions, constraints, registries or input."""


class VersionError(ResolverError):
    """Invalid semantic version string."""


# ---- semantic versions ----------------------------------------------------------

def _pre_tuple(pre: tuple[Union[int, str], ...]) -> tuple:
    return tuple((0, p) if isinstance(p, int) else (1, p) for p in pre)


@total_ordering
@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: tuple[Union[int, str], ...] = ()

    def __post_init__(self) -> None:
        for value in (self.major, self.minor, self.patch):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise VersionError("version components must be non-negative ints")
        if not isinstance(self.prerelease, tuple):
            object.__setattr__(self, "prerelease", tuple(self.prerelease))

    @classmethod
    def parse(cls, text: Union[str, "Version"]) -> "Version":
        if isinstance(text, Version):
            return text
        if not isinstance(text, str):
            raise VersionError(f"invalid version: {text!r}")
        m = _VERSION_RE.match(text.strip())
        if not m:
            raise VersionError(f"invalid semantic version: {text!r}")
        major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
        pre_raw = m.group(4)
        pre: list[Union[int, str]] = []
        if pre_raw:
            for ident in pre_raw.split("."):
                if not ident:
                    raise VersionError(f"invalid prerelease identifier in {text!r}")
                if ident.isdigit():
                    if len(ident) > 1 and ident.startswith("0"):
                        raise VersionError(f"leading zero in numeric prerelease: {text!r}")
                    pre.append(int(ident))
                else:
                    pre.append(ident)
        return cls(major, minor, patch, tuple(pre))

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def base(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def _key(self) -> tuple:
        return (self.major, self.minor, self.patch,
                0 if self.prerelease else 1, _pre_tuple(self.prerelease))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            base += "-" + ".".join(str(p) for p in self.prerelease)
        return base


# ---- constraints ----------------------------------------------------------------

Matcher = tuple[str, Version]   # (op, version) with op in > >= < <= =


class Constraint:
    """Conjunction of version matchers plus prerelease handling."""

    def __init__(self, matchers: Sequence[Matcher] = ()) -> None:
        self.matchers: tuple[Matcher, ...] = tuple(matchers)

    @classmethod
    def any(cls) -> "Constraint":
        return cls(())

    @classmethod
    def parse(cls, text: Union[str, "Constraint"]) -> "Constraint":
        if isinstance(text, Constraint):
            return text
        if not isinstance(text, str):
            raise ResolverError(f"invalid constraint: {text!r}")
        raw = text.strip()
        if not raw or raw in ("*", "x", "X"):
            return cls(())
        # Hyphen range: "1.2.3 - 2.3.4".
        if " - " in raw:
            low_raw, _, high_raw = raw.partition(" - ")
            low = _parse_partial(low_raw.strip())
            high = _parse_partial(high_raw.strip())
            matchers = [(">=", low[0])]
            matchers.extend(_upper_matchers(high[0], high[1], inclusive=True))
            return cls(matchers)
        if "||" in raw:
            raise ResolverError(f"OR constraints are not supported: {text!r}")
        normalized = re.sub(r"(>=|<=|==|>|<|=|\^|~)\s+", r"\1", raw)
        parts = [p.strip() for p in re.split(r"[,\s]+", normalized) if p.strip()]
        matchers: list[Matcher] = []
        for part in parts:
            matchers.extend(_parse_single(part, text))
        if not matchers:
            return cls(())
        return cls(matchers)

    def matches(self, version: Version) -> bool:
        if not isinstance(version, Version):
            version = Version.parse(version)
        for op, bound in self.matchers:
            if not _compare(op, version, bound):
                return False
        if version.prerelease:
            # Prereleases only match when a comparator explicitly mentions a
            # prerelease of the same major.minor.patch tuple.
            if not any(bound.prerelease and bound.base == version.base
                       for _, bound in self.matchers):
                return False
        return True

    def __repr__(self) -> str:
        return f"Constraint({str(self)!r})"

    def __str__(self) -> str:
        return ", ".join(f"{op}{ver}" for op, ver in self.matchers)


def _compare(op: str, left: Version, right: Version) -> bool:
    if op == ">=":
        return left >= right
    if op == "<=":
        return left <= right
    if op == ">":
        return left > right
    if op == "<":
        return left < right
    if op in ("=", "=="):
        return left == right
    raise ResolverError(f"unknown comparator: {op!r}")


def _parse_partial(text: str) -> tuple[Version, int]:
    """Parse possibly partial version; return (version with zeros, precision 1..3)."""
    m = _PARTIAL_RE.match(text)
    if not m:
        raise ResolverError(f"invalid version in constraint: {text!r}")
    raw_parts = [m.group(1), m.group(2), m.group(3)]
    nums: list[int] = []
    precision = 0
    wildcard = False
    for i, part in enumerate(raw_parts):
        if part is None:
            break
        if part in ("x", "X", "*"):
            wildcard = True
            break
        nums.append(int(part))
        precision = i + 1
    if wildcard and precision == 0:
        return Version(0, 0, 0), 1
    if not nums:
        raise ResolverError(f"invalid version in constraint: {text!r}")
    while len(nums) < 3:
        nums.append(0)
    major, minor, patch = nums[:3]
    pre_raw = m.group(4)
    pre: list[Union[int, str]] = []
    if pre_raw and not wildcard:
        for ident in pre_raw.split("."):
            if ident.isdigit():
                pre.append(int(ident))
            else:
                pre.append(ident)
    if wildcard:
        precision = max(1, precision)
    return Version(major, minor, patch, tuple(pre)), precision


def _upper_matchers(version: Version, precision: int, *, inclusive: bool) -> list[Matcher]:
    """Build exclusive upper bounds for partial ranges."""
    if precision >= 3:
        if inclusive:
            return [("<=", version)]
        return [("<", version)]
    if precision == 2:
        return [("<", Version(version.major, version.minor + 1, 0))]
    if precision == 1:
        return [("<", Version(version.major + 1, 0, 0))]
    return []


def _parse_single(part: str, whole: str) -> list[Matcher]:
    m = _OP_RE.match(part)
    if not m:
        raise ResolverError(f"invalid constraint token {part!r} in {whole!r}")
    op = m.group(1) or ""
    body = m.group(2).strip()
    if not body:
        raise ResolverError(f"missing version after operator in {whole!r}")
    if body in ("*", "x", "X"):
        if op in ("", "=", "=="):
            return []
        raise ResolverError(f"operator {op!r} cannot be applied to wildcard in {whole!r}")
    if op == "^":
        version, precision = _parse_partial(body)
        if version.major > 0 or precision == 1:
            upper = Version(version.major + 1, 0, 0)
        elif version.minor > 0 or precision == 2:
            upper = Version(0, version.minor + 1, 0)
        else:
            upper = Version(0, 0, version.patch + 1)
        return [(">=", version), ("<", upper)]
    if op == "~":
        version, precision = _parse_partial(body)
        if precision >= 2:
            upper = Version(version.major, version.minor + 1, 0)
        else:
            upper = Version(version.major + 1, 0, 0)
        return [(">=", version), ("<", upper)]
    if op in ("", "=", "=="):
        m_full = _VERSION_RE.match(body)
        if m_full:
            return [("=", Version.parse(body))]
        version, precision = _parse_partial(body)
        matchers: list[Matcher] = [(">=", version)]
        matchers.extend(_upper_matchers(version, precision, inclusive=False))
        return matchers
    # Explicit comparison operator with full or partial version.
    if _VERSION_RE.match(body):
        version = Version.parse(body)
        precision = 3
    else:
        version, precision = _parse_partial(body)
    if op == "==":
        op = "="
    if op in ("<", "<=") and precision < 3:
        upper = _upper_matchers(version, precision, inclusive=(op == "<="))
        if not upper:
            raise ResolverError(f"invalid version {body!r} for operator {op!r} in {whole!r}")
        return upper
    return [(op, version)]


def parse_package_requirement(text: str) -> tuple[str, Constraint]:
    """Parse ``name@^1.0``, ``name>=1.0`` or ``name`` into (name, constraint)."""
    if not isinstance(text, str) or not text.strip():
        raise ResolverError("empty package requirement")
    raw = text.strip()
    split_at = None
    for i, ch in enumerate(raw):
        if ch in "@<>=~^" or ch.isspace():
            split_at = i
            break
    if split_at is None:
        name, spec = raw, ""
    else:
        name = raw[:split_at]
        spec = raw[split_at:].strip()
        if spec.startswith("@"):
            spec = spec[1:].strip()
    name = name.strip()
    if not _NAME_RE.match(name):
        raise ResolverError(f"invalid package name: {name!r}")
    return name, Constraint.parse(spec or "*")


# ---- registry ---------------------------------------------------------------------

@dataclass(frozen=True)
class PackageSpec:
    name: str
    version: Version
    dependencies: Mapping[str, str] = field(default_factory=dict)


class Registry:
    def __init__(self) -> None:
        self._packages: dict[str, dict[Version, PackageSpec]] = {}

    def add(self, name: str, version: Union[str, Version],
            dependencies: Optional[Mapping[str, str]] = None) -> PackageSpec:
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise ResolverError(f"invalid package name: {name!r}")
        ver = Version.parse(version)
        deps: dict[str, str] = {}
        for dep, req in (dependencies or {}).items():
            if not isinstance(dep, str) or not _NAME_RE.match(dep):
                raise ResolverError(f"invalid dependency name: {dep!r}")
            if not isinstance(req, str):
                raise ResolverError(f"invalid requirement for {dep}: {req!r}")
            Constraint.parse(req)   # validate syntax eagerly
            deps[dep] = req.strip()
        specs = self._packages.setdefault(name, {})
        if ver in specs:
            raise ResolverError(f"duplicate package version: {name}@{ver}")
        spec = PackageSpec(name, ver, deps)
        specs[ver] = spec
        return spec

    def add_spec(self, spec: PackageSpec) -> None:
        self.add(spec.name, spec.version, spec.dependencies)

    def get(self, name: str, version: Version) -> PackageSpec:
        return self._packages[name][version]

    def versions(self, name: str, *,
                 descending: bool = True) -> list[Version]:
        return sorted(self._packages.get(name, {}), reverse=descending)

    def __contains__(self, name: object) -> bool:
        return name in self._packages

    def package_names(self) -> list[str]:
        return sorted(self._packages)

    def to_dict(self) -> dict[str, dict[str, dict[str, Any]]]:
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for name in sorted(self._packages):
            out[name] = {}
            for ver in sorted(self._packages[name]):
                out[name][str(ver)] = {
                    "dependencies": dict(sorted(self._packages[name][ver].dependencies.items()))}
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Registry":
        if not isinstance(data, Mapping):
            raise ResolverError("registry data must be a mapping")
        table = data.get("packages", data)
        if not isinstance(table, Mapping):
            raise ResolverError("registry 'packages' must be a mapping")
        reg = cls()
        for name, versions in table.items():
            if not isinstance(name, str) or not _NAME_RE.match(name):
                raise ResolverError(f"invalid package name: {name!r}")
            if not isinstance(versions, Mapping):
                raise ResolverError(f"versions for {name} must be a mapping")
            for ver, meta in versions.items():
                if meta is None:
                    deps: Mapping[str, str] = {}
                elif isinstance(meta, Mapping) and "dependencies" in meta:
                    deps = meta["dependencies"] or {}
                elif isinstance(meta, Mapping):
                    deps = meta
                else:
                    raise ResolverError(f"invalid metadata for {name}@{ver}")
                if not isinstance(deps, Mapping):
                    raise ResolverError(f"dependencies for {name}@{ver} must be a mapping")
                reg.add(name, ver, dict(deps))
        return reg

    @classmethod
    def from_json(cls, text: str) -> "Registry":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ResolverError(f"invalid registry JSON: {exc}") from exc
        return cls.from_dict(data)


# ---- conflicts & resolver ---------------------------------------------------------

@dataclass
class Conflict:
    package: str
    constraints: list[dict[str, str]]
    available: list[str]
    reason: str

    def __str__(self) -> str:
        lines = [f"cannot resolve dependency '{self.package}': {self.reason}"]
        for item in self.constraints:
            lines.append(
                f"  required by {item['requester']}: {item['requirement']}")
        if self.available:
            lines.append(f"  available: {', '.join(self.available)}")
        else:
            lines.append("  available: (none)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "reason": self.reason,
            "constraints": [dict(c) for c in self.constraints],
            "available": list(self.available),
        }


class ResolutionError(ResolverError):
    def __init__(self, conflicts: Sequence[Conflict]) -> None:
        self.conflicts: list[Conflict] = list(conflicts)
        if self.conflicts:
            message = "\n".join(str(c) for c in self.conflicts)
        else:
            message = "dependency resolution failed"
        super().__init__(message)

    @property
    def package(self) -> Optional[str]:
        return self.conflicts[0].package if self.conflicts else None


class Resolver:
    def __init__(self, registry: Registry, *,
                 prefer: Optional[Mapping[str, Union[str, Version]]] = None,
                 max_steps: int = 100000) -> None:
        if not isinstance(registry, Registry):
            raise ResolverError("registry must be a Registry")
        self.registry = registry
        self.prefer: dict[str, Version] = {}
        for name, ver in (prefer or {}).items():
            self.prefer[name] = Version.parse(ver)
        self.max_steps = max_steps
        self._steps = 0

    def resolve(self, requirements: Mapping[str, Union[str, Constraint]]) -> dict[str, Version]:
        if not isinstance(requirements, Mapping):
            raise ResolverError("requirements must be a mapping")
        constraints: dict[str, list[tuple[Constraint, str, str]]] = {}
        for name, req in requirements.items():
            if not isinstance(name, str) or not _NAME_RE.match(name):
                raise ResolverError(f"invalid package name: {name!r}")
            con = req if isinstance(req, Constraint) else Constraint.parse(str(req))
            raw = str(req)
            constraints.setdefault(name, []).append((con, "<root>", raw))
        self._steps = 0
        result, conflicts = self._search({}, constraints)
        if result is None:
            raise ResolutionError(conflicts)
        return dict(sorted(result.items(), key=lambda kv: kv[0]))

    def _available(self, name: str) -> list[str]:
        return [str(v) for v in self.registry.versions(name, descending=False)]

    def _format_constraints(self, entries: Sequence[tuple[Constraint, str, str]]) -> list[dict[str, str]]:
        return [{"requester": requester, "requirement": raw}
                for _, requester, raw in entries]

    def _candidates(self, name: str,
                    constraints: Mapping[str, Sequence[tuple[Constraint, str, str]]]) -> list[Version]:
        entries = constraints.get(name, ())
        versions = self.registry.versions(name, descending=True)
        matches = [v for v in versions if all(con.matches(v) for con, _, _ in entries)]
        preferred = self.prefer.get(name)
        if preferred is not None and preferred in matches:
            matches.remove(preferred)
            matches.insert(0, preferred)
        return matches

    def _search(self, assignment: dict[str, Version],
                constraints: dict[str, list[tuple[Constraint, str, str]]]):
        self._steps += 1
        if self._steps > self.max_steps:
            conflict = Conflict(
                package="*", constraints=[], available=[],
                reason=f"search limit exceeded ({self.max_steps} steps)")
            return None, [conflict]
        # Verify all assignments against current constraints.
        for name in sorted(assignment):
            version = assignment[name]
            entries = constraints.get(name, ())
            for con, requester, raw in entries:
                if not con.matches(version):
                    conflict = Conflict(
                        package=name,
                        constraints=self._format_constraints(entries),
                        available=self._available(name),
                        reason=f"{requester} requires {raw}, but {name}@{version} is selected",
                    )
                    return None, [conflict]
        unresolved = [n for n in constraints if n not in assignment]
        if not unresolved:
            return assignment, []
        unresolved.sort(key=lambda n: (len(self._candidates(n, constraints)), n))
        name = unresolved[0]
        candidates = self._candidates(name, constraints)
        if not candidates:
            entries = constraints[name]
            if name not in self.registry:
                reason = "package not in registry"
            else:
                reason = "no version satisfies all constraints"
            conflict = Conflict(
                package=name,
                constraints=self._format_constraints(entries),
                available=self._available(name),
                reason=reason,
            )
            return None, [conflict]
        collected: list[Conflict] = []
        seen: set[tuple] = set()
        for version in candidates:
            spec = self.registry.get(name, version)
            new_assignment = dict(assignment)
            new_assignment[name] = version
            new_constraints = {k: list(v) for k, v in constraints.items()}
            for dep in sorted(spec.dependencies):
                raw = spec.dependencies[dep]
                con = Constraint.parse(raw)
                new_constraints.setdefault(dep, []).append(
                    (con, f"{name}@{version}", raw))
            result, conflicts = self._search(new_assignment, new_constraints)
            if result is not None:
                return result, []
            for conf in conflicts:
                key = (conf.package, conf.reason,
                       tuple(sorted((c["requester"], c["requirement"]) for c in conf.constraints)))
                if key not in seen:
                    seen.add(key)
                    collected.append(conf)
        return None, collected[:10]


def install_order(registry: Registry, resolved: Mapping[str, Union[str, Version]]
                  ) -> list[tuple[str, Version]]:
    """Dependency-first deterministic install plan for a resolved map."""
    versions = {name: Version.parse(ver) for name, ver in resolved.items()}
    order: list[tuple[str, Version]] = []
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        if name not in versions:
            return
        try:
            spec = registry.get(name, versions[name])
        except KeyError as exc:
            raise ResolverError(f"resolved package missing from registry: {name}@{versions[name]}") from exc
        for dep in sorted(spec.dependencies):
            if dep in versions:
                visit(dep)
        order.append((name, versions[name]))

    for root in sorted(versions):
        visit(root)
    return order


# ---- CLI ----------------------------------------------------------------------------

def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_127_sat_resolver.py")
    if suite.countTestCases() == 0:
        print("no sat resolver tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": semantic-version SAT dependency resolver verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="sat_resolver",
        description="Semantic-version SAT dependency resolver for `wh add`/`wh update`")
    parser.add_argument("--registry", required=True, help="registry JSON file")
    parser.add_argument("--root", nargs="+", required=True,
                        help="root requirements, e.g. a@^1.0 b>=2.0")
    parser.add_argument("--prefer", action="append", default=[],
                        help="preferred pin name=version (repeatable)")
    parser.add_argument("--json", action="store_true", help="emit JSON result")
    args = parser.parse_args(args_list)
    try:
        reg_path = Path(args.registry)
        if not reg_path.is_file():
            raise ResolverError(f"registry file not found: {reg_path}")
        registry = Registry.from_json(reg_path.read_text(encoding="utf-8"))
        requirements: dict[str, Constraint] = {}
        for item in args.root:
            name, con = parse_package_requirement(item)
            requirements[name] = con
        prefer: dict[str, str] = {}
        for pin in args.prefer:
            if "=" not in pin:
                raise ResolverError(f"invalid --prefer value (expected name=version): {pin!r}")
            pname, _, pver = pin.partition("=")
            prefer[pname.strip()] = pver.strip()
        resolver = Resolver(registry, prefer=prefer)
        resolved = resolver.resolve(requirements)
    except ResolutionError as exc:
        print(f"resolution failed:\n{exc}", file=sys.stderr)
        return 1
    except (ResolverError, OSError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    plan = install_order(registry, resolved)
    if args.json:
        print(json.dumps({
            "ok": True,
            "resolved": {name: str(ver) for name, ver in resolved.items()},
            "install_order": [[name, str(ver)] for name, ver in plan],
        }, indent=2))
    else:
        for name, ver in plan:
            print(f"{name} == {ver}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
