"""WHISP-661: semver constraint solver and conflict explainer.

Implements Semantic Versioning 2.0.0 precedence (major/minor/patch plus
dot-separated prerelease identifiers, build metadata ignored for
ordering) together with the dependency-range syntax Whisper packages use:

===========  ==========================================================
``1.2.3``    exact version
``=1.2.3``   exact version (``==`` is accepted too)
``>=1.2``    comparator on a partial version (missing parts are zero)
``^1.2.3``   compatible-with: ``>=1.2.3 <2.0.0`` (``^0.2.3`` -> ``<0.3.0``)
``~1.2.3``   approximately: ``>=1.2.3 <1.3.0``
``1.x``      wildcard: ``>=1.0.0 <2.0.0`` (``1.2.*`` -> ``>=1.2.0 <1.3.0``)
``1.2 - 2.0`` hyphen range: ``>=1.2.0 <=2.0.0``
``a, b``     conjunction (AND) - every clause must hold
``a || b``   disjunction (OR) - at least one side must hold
===========  ==========================================================

Prereleases follow npm's rule: a prerelease version only satisfies a
comparator set when that set itself mentions a prerelease of the same
``major.minor.patch`` tuple, so ``^1.2.3`` never silently selects
``1.3.0-rc.1``.

On top of the range algebra the module ships a small backtracking
resolver (:func:`solve`) for a registry of packages with transitive
dependencies. When no assignment exists it raises :class:`ConflictError`
whose ``explain()`` names the blocking package, every requirement that
pinned it (with the package that introduced each one), the versions that
were available, and the highest candidate that came closest - the
information a human actually needs to fix a dependency conflict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import total_ordering
from typing import Iterable, Mapping, Sequence

__all__ = [
    "SemverError",
    "VersionError",
    "ConstraintError",
    "ConflictError",
    "Version",
    "Constraint",
    "Requirement",
    "Registry",
    "parse_version",
    "parse_constraint",
    "satisfies",
    "max_satisfying",
    "min_satisfying",
    "solve",
    "explain_incompatibility",
]

# Strict SemVer 2.0.0. Numeric identifiers have no leading zeroes.
_VERSION_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)
# Partial version as used inside a range: 1, 1.2, 1.2.3-rc.1, 1.x, 1.2.*
_PARTIAL_RE = re.compile(
    r"^v?(\d+|[xX*])"
    r"(?:\.(\d+|[xX*]))?"
    r"(?:\.(\d+|[xX*]))?"
    r"(?:-([0-9a-zA-Z.-]+))?"
    r"(?:\+([0-9a-zA-Z.-]+))?$"
)
_OPERATORS = (">=", "<=", "!=", "==", ">", "<", "=")


class SemverError(ValueError):
    """Base class for every semver failure."""


class VersionError(SemverError):
    """A string is not a valid semantic version."""


class ConstraintError(SemverError):
    """A string is not a valid version range."""


def _parse_prerelease(text: str | None) -> tuple:
    if not text:
        return ()
    return tuple(
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in text.split(".")
    )


@total_ordering
@dataclass(frozen=True)
class Version:
    """An immutable semantic version, ordered by SemVer precedence."""

    major: int
    minor: int = 0
    patch: int = 0
    prerelease: tuple = ()
    build: str = ""

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise VersionError(f"version component {name}={value!r} must be a non-negative int")
        if isinstance(self.prerelease, str):
            object.__setattr__(self, "prerelease", _parse_prerelease(self.prerelease))

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def _precedence(self) -> tuple:
        # A release outranks every prerelease of the same core.
        return (self.core, (1,) if not self.prerelease else (0, self.prerelease))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() < other._precedence()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence() == other._precedence()

    def __hash__(self) -> int:
        return hash(self._precedence())

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(
                str(num) if kind == 0 else name for kind, num, name in self.prerelease
            )
        if self.build:
            text += "+" + self.build
        return text

    def bump(self, part: str) -> "Version":
        """Return the caret/tilde upper bound helper for ``major``/``minor``/``patch``."""
        if part == "major":
            return Version(self.major + 1, 0, 0)
        if part == "minor":
            return Version(self.major, self.minor + 1, 0)
        if part == "patch":
            return Version(self.major, self.minor, self.patch + 1)
        raise VersionError(f"unknown bump part {part!r}")


def parse_version(text: str) -> Version:
    """Parse a full ``MAJOR.MINOR.PATCH[-pre][+build]`` string."""
    if isinstance(text, Version):
        return text
    if not isinstance(text, str):
        raise VersionError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.match(text.strip())
    if not match:
        raise VersionError(
            f"invalid semantic version {text!r}: expected MAJOR.MINOR.PATCH with optional "
            "'-prerelease' and '+build' (numeric identifiers may not have leading zeroes)"
        )
    return Version(
        int(match.group(1)), int(match.group(2)), int(match.group(3)),
        _parse_prerelease(match.group(4)), match.group(5) or "",
    )


@dataclass(frozen=True)
class _Partial:
    """A possibly-incomplete version plus the number of parts given."""

    major: int | None
    minor: int | None
    patch: int | None
    prerelease: tuple
    build: str
    parts: int

    @property
    def is_any(self) -> bool:
        return self.parts == 0

    def floor(self) -> Version:
        return Version(self.major or 0, self.minor or 0, self.patch or 0,
                       self.prerelease, self.build)


def _parse_partial(text: str, *, context: str) -> _Partial:
    text = text.strip()
    if text in ("", "*", "x", "X", "latest"):
        return _Partial(None, None, None, (), "", 0)
    match = _PARTIAL_RE.match(text)
    if not match:
        raise ConstraintError(f"invalid version {text!r} in range {context!r}")
    groups = [match.group(1), match.group(2), match.group(3)]
    values: list[int | None] = []
    wildcard_started = False
    for raw in groups:
        if raw is None or raw in ("x", "X", "*"):
            wildcard_started = True
            values.append(None)
        elif wildcard_started:
            raise ConstraintError(
                f"invalid version {text!r} in range {context!r}: wildcard must come last"
            )
        else:
            values.append(int(raw))
    parts = sum(1 for value in values if value is not None)
    return _Partial(values[0], values[1], values[2],
                    _parse_prerelease(match.group(4)), match.group(5) or "", parts)


@dataclass(frozen=True)
class _Comparator:
    op: str
    version: Version

    def allows(self, version: Version) -> bool:
        if self.op == ">=":
            return version >= self.version
        if self.op == ">":
            return version > self.version
        if self.op == "<=":
            return version <= self.version
        if self.op == "<":
            return version < self.version
        if self.op == "!=":
            return version != self.version
        return version == self.version

    def __str__(self) -> str:
        return f"{self.op}{self.version}"


@dataclass(frozen=True)
class Constraint:
    """A disjunction of conjunctions of comparators."""

    raw: str
    clauses: tuple[tuple[_Comparator, ...], ...]
    prerelease_cores: frozenset[tuple[int, int, int]] = frozenset()

    def allows(self, version: Version | str) -> bool:
        version = parse_version(version) if isinstance(version, str) else version
        if version.is_prerelease and version.core not in self.prerelease_cores:
            return False
        for clause in self.clauses:
            if all(comp.allows(version) for comp in clause):
                return True
        return False

    def allows_set(self, versions: Iterable[Version]) -> list[Version]:
        return [v for v in versions if self.allows(v)]

    def why_not(self, version: Version | str) -> str:
        """Explain, in one line, why ``version`` is rejected (empty if allowed)."""
        version = parse_version(version) if isinstance(version, str) else version
        if self.allows(version):
            return ""
        if version.is_prerelease and version.core not in self.prerelease_cores:
            return (f"{version} is a prerelease and {self.raw!r} does not opt in to "
                    f"prereleases of {version.major}.{version.minor}.{version.patch}")
        failures = []
        for index, clause in enumerate(self.clauses, start=1):
            broken = [str(comp) for comp in clause if not comp.allows(version)]
            label = " and ".join(str(comp) for comp in clause) or "*"
            failures.append(f"clause {index} ({label}) needs {' and '.join(broken)}")
        return f"{version} fails {self.raw!r}: " + "; ".join(failures)

    def __str__(self) -> str:
        if len(self.clauses) == 1:
            return " ".join(str(c) for c in self.clauses[0]) or "*"
        return " || ".join(" ".join(str(c) for c in clause) or "*" for clause in self.clauses)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Constraint):
            return NotImplemented
        return self.clauses == other.clauses

    def __hash__(self) -> int:
        return hash(self.clauses)


def _range_from_partial(partial: _Partial, operator: str, raw: str) -> tuple[_Comparator, ...]:
    """Expand a comparator that may use wildcards into concrete comparators."""
    if partial.is_any:
        if operator in ("=", "=="):
            return ()
        raise ConstraintError(f"operator {operator!r} cannot be combined with wildcard {raw!r}")
    if partial.patch is not None:
        return (_Comparator(operator or "=", partial.floor()),)
    if partial.minor is None:
        low = Version(partial.major or 0, 0, 0)
        high = Version((partial.major or 0) + 1, 0, 0)
    else:
        low = Version(partial.major or 0, partial.minor or 0, 0)
        high = Version(partial.major or 0, (partial.minor or 0) + 1, 0)
    if operator in ("=", "=="):
        return (_Comparator(">=", low), _Comparator("<", high))
    # "<1.x" means below the whole 1.x band, ">1.x" means the band is used up.
    if operator == "<":
        return (_Comparator("<", low),)
    if operator == ">=":
        return (_Comparator(">=", low),)
    if operator == ">":
        return (_Comparator(">=", high),)
    if operator == "<=":
        return (_Comparator("<", high),)
    raise ConstraintError(f"operator {operator!r} cannot be combined with wildcard {raw!r}")


def _expand_caret(partial: _Partial, raw: str) -> tuple[_Comparator, ...]:
    floor = partial.floor()
    if partial.major and partial.major > 0 or partial.minor is None:
        upper = Version((partial.major or 0) + 1, 0, 0)
    elif partial.minor and partial.minor > 0:
        upper = Version(0, partial.minor + 1, 0)
    elif partial.patch is not None:
        upper = Version(0, 0, (partial.patch or 0) + 1)
    else:
        upper = Version(0, (partial.minor or 0) + 1, 0)
    return (_Comparator(">=", floor), _Comparator("<", upper))


def _expand_tilde(partial: _Partial, raw: str) -> tuple[_Comparator, ...]:
    floor = partial.floor()
    if partial.minor is None:
        upper = Version((partial.major or 0) + 1, 0, 0)
    else:
        upper = Version(partial.major or 0, (partial.minor or 0) + 1, 0)
    return (_Comparator(">=", floor), _Comparator("<", upper))


def _parse_clause(text: str, raw: str) -> tuple[tuple[_Comparator, ...], set]:
    """Parse one whitespace/comma separated conjunction into comparators."""
    text = text.strip()
    if not text:
        return (), set()
    # Hyphen range: "1.2 - 2.0" (spaces around the dash are mandatory).
    hyphen = re.split(r"\s+-\s+", text)
    if len(hyphen) == 2:
        low = _parse_partial(hyphen[0], context=raw)
        high = _parse_partial(hyphen[1], context=raw)
        comparators: list[_Comparator] = [_Comparator(">=", low.floor())]
        if high.minor is None and not high.is_any:
            comparators.append(_Comparator("<", Version((high.major or 0) + 1, 0, 0)))
        elif high.patch is None and not high.is_any:
            comparators.append(_Comparator("<", Version(high.major or 0, (high.minor or 0) + 1, 0)))
        else:
            comparators.append(_Comparator("<=", high.floor()))
        return tuple(comparators), {low.floor().core, high.floor().core}
    if len(hyphen) > 2:
        raise ConstraintError(f"invalid hyphen range {text!r} in {raw!r}")

    parts = [piece for piece in re.split(r"[,\s]+", text) if piece]
    comparators = []
    prerelease_cores: set = set()
    for piece in parts:
        operator = ""
        body = piece
        for candidate in _OPERATORS:
            if piece.startswith(candidate):
                operator = candidate
                body = piece[len(candidate):]
                break
        if body == "":
            raise ConstraintError(f"missing version after operator {operator!r} in {raw!r}")
        if body.startswith("^"):
            partial = _parse_partial(body[1:], context=raw)
            comparators.extend(_expand_caret(partial, raw))
            prerelease_cores.add(partial.floor().core)
            continue
        if body.startswith("~"):
            partial = _parse_partial(body[1:], context=raw)
            comparators.extend(_expand_tilde(partial, raw))
            prerelease_cores.add(partial.floor().core)
            continue
        partial = _parse_partial(body, context=raw)
        if partial.prerelease:
            prerelease_cores.add(partial.floor().core)
        comparators.extend(_range_from_partial(partial, operator or "=", raw))
    return tuple(comparators), prerelease_cores


def parse_constraint(text: str | Constraint) -> Constraint:
    """Parse a range expression into a :class:`Constraint`."""
    if isinstance(text, Constraint):
        return text
    if not isinstance(text, str):
        raise ConstraintError(f"version range must be a string, got {type(text).__name__}")
    raw = text.strip()
    if not raw:
        raise ConstraintError("empty version range")
    clauses = []
    prerelease_cores: set = set()
    for alternative in raw.split("||"):
        alt = alternative.strip()
        if not alt:
            raise ConstraintError(f"empty alternative in range {raw!r}")
        comparators, cores = _parse_clause(alt, raw)
        clauses.append(comparators)
        prerelease_cores |= cores
    return Constraint(raw=raw, clauses=tuple(clauses), prerelease_cores=frozenset(prerelease_cores))


def satisfies(version: str | Version, spec: str | Constraint) -> bool:
    """True iff ``version`` is allowed by ``spec``."""
    return parse_constraint(spec).allows(parse_version(version) if isinstance(version, str) else version)


def _sorted_versions(versions: Iterable[str | Version]) -> list[Version]:
    return sorted((parse_version(v) if isinstance(v, str) else v for v in versions), reverse=True)


def max_satisfying(versions: Iterable[str | Version], spec: str | Constraint) -> Version | None:
    """Highest version allowed by ``spec`` (``None`` when nothing matches)."""
    constraint = parse_constraint(spec)
    matches = [v for v in _sorted_versions(versions) if constraint.allows(v)]
    return matches[0] if matches else None


def min_satisfying(versions: Iterable[str | Version], spec: str | Constraint) -> Version | None:
    """Lowest version allowed by ``spec`` (``None`` when nothing matches)."""
    constraint = parse_constraint(spec)
    matches = [v for v in _sorted_versions(versions) if constraint.allows(v)]
    return matches[-1] if matches else None


def explain_incompatibility(spec_a: str | Constraint, spec_b: str | Constraint,
                            versions: Sequence[str | Version] = ()) -> str:
    """Describe why two ranges cannot hold at the same time, or return ``""``."""
    first, second = parse_constraint(spec_a), parse_constraint(spec_b)
    candidates = _sorted_versions(versions) if versions else _probe_versions(first, second)
    both = [v for v in candidates if first.allows(v) and second.allows(v)]
    if both:
        return ""
    only_a = [v for v in candidates if first.allows(v)]
    only_b = [v for v in candidates if second.allows(v)]
    lines = [f"{first.raw} and {second.raw} have no version in common."]
    lines.append("  " + (f"{first.raw} allows: " + ", ".join(map(str, only_a[:6])) if only_a
                         else f"{first.raw} allows nothing from the candidate set"))
    lines.append("  " + (f"{second.raw} allows: " + ", ".join(map(str, only_b[:6])) if only_b
                         else f"{second.raw} allows nothing from the candidate set"))
    if not only_a or not only_b:
        lines.append("  NOTE: one side rejects every candidate; check for a typo or an "
                     "impossible range such as '>=2.0.0, <1.0.0'.")
    return "\n".join(lines)


def _probe_versions(*constraints: Constraint) -> list[Version]:
    """Sample interesting boundaries when the caller supplied no version list."""
    probes = {Version(0, 0, 0)}
    for constraint in constraints:
        for clause in constraint.clauses:
            for comp in clause:
                v = comp.version
                probes.update({v, Version(v.major, v.minor, v.patch + 1),
                               Version(v.major, v.minor + 1, 0), Version(v.major + 1, 0, 0)})
                if v.major:
                    probes.add(Version(v.major - 1, 0, 0))
    return sorted(probes, reverse=True)


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Requirement:
    """One package constraint plus who asked for it."""

    name: str
    constraint: Constraint
    source: str = "root"

    @classmethod
    def make(cls, name: str, spec: str | Constraint, source: str = "root") -> "Requirement":
        return cls(name=name, constraint=parse_constraint(spec), source=source)

    def __str__(self) -> str:
        return f"{self.source} requires {self.name} {self.constraint.raw}"


class Registry:
    """An in-memory package index: name -> versions -> dependency specs."""

    def __init__(self, packages: Mapping | None = None) -> None:
        self._versions: dict[str, dict[Version, dict[str, str]]] = {}
        if packages:
            self.load(packages)

    def add(self, name: str, version: str | Version,
            dependencies: Mapping[str, str] | None = None) -> "Registry":
        parsed = parse_version(version) if isinstance(version, str) else version
        deps = {str(k): str(v) for k, v in (dependencies or {}).items()}
        self._versions.setdefault(name, {})[parsed] = deps
        return self

    def load(self, packages: Mapping) -> "Registry":
        """Accept ``{name: [version, ...]}`` or ``{name: {version: {dep: spec}}}``."""
        for name, entry in packages.items():
            if isinstance(entry, Mapping):
                for version, deps in entry.items():
                    self.add(name, version, deps if isinstance(deps, Mapping) else None)
            elif isinstance(entry, (list, tuple, set)):
                for version in entry:
                    self.add(name, version)
            else:
                self.add(name, entry)
        return self

    def versions(self, name: str) -> list[Version]:
        return sorted(self._versions.get(name, {}), reverse=True)

    def dependencies(self, name: str, version: str | Version) -> dict[str, str]:
        parsed = parse_version(version) if isinstance(version, str) else version
        return dict(self._versions.get(name, {}).get(parsed, {}))

    def __contains__(self, name: object) -> bool:
        return name in self._versions

    def __len__(self) -> int:
        return sum(len(v) for v in self._versions.values())


class ConflictError(SemverError):
    """Raised when no version assignment satisfies every requirement."""

    def __init__(self, package: str, requirements: Sequence[Requirement],
                 available: Sequence[Version], trail: Sequence[str] = ()) -> None:
        self.package = package
        self.requirements = tuple(requirements)
        self.available = tuple(available)
        self.trail = tuple(trail)
        super().__init__(self.explain())

    def explain(self) -> str:
        lines = [f"cannot resolve {self.package}: no available version satisfies "
                 f"{len(self.requirements)} requirement(s)"]
        for requirement in self.requirements:
            lines.append(f"  - {requirement}")
        if self.available:
            lines.append("  available: " + ", ".join(str(v) for v in self.available[:10])
                         + (" ..." if len(self.available) > 10 else ""))
        else:
            lines.append("  available: none (package is not in the registry)")
        if self.available:
            best = None
            best_count = -1
            for version in self.available:
                count = sum(1 for r in self.requirements if r.constraint.allows(version))
                if count > best_count:
                    best, best_count = version, count
            if best is not None and best_count < len(self.requirements):
                broken = [r for r in self.requirements if not r.constraint.allows(best)]
                lines.append(f"  closest candidate: {best} satisfies "
                             f"{best_count}/{len(self.requirements)} requirements")
                for requirement in broken:
                    lines.append(f"    {best} is rejected by {requirement.constraint.raw} "
                                 f"from {requirement.source}")
        if self.trail:
            lines.append("  resolution path: " + " -> ".join(self.trail))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "package": self.package,
            "requirements": [
                {"name": r.name, "constraint": r.constraint.raw, "source": r.source}
                for r in self.requirements
            ],
            "available": [str(v) for v in self.available],
        }


@dataclass
class Solution:
    """A resolved dependency graph."""

    versions: dict[str, Version]
    selected_by: dict[str, list[Requirement]] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Version:
        return self.versions[name]

    def __contains__(self, name: object) -> bool:
        return name in self.versions

    def __len__(self) -> int:
        return len(self.versions)

    def to_dict(self) -> dict[str, str]:
        return {name: str(version) for name, version in sorted(self.versions.items())}


def solve(requirements: Mapping[str, str] | Iterable[Requirement | tuple[str, str]],
          registry: Registry | Mapping, *, prefer: str = "max") -> Solution:
    """Resolve ``requirements`` against ``registry`` by backtracking.

    ``requirements`` is either ``{name: spec}`` or an iterable of
    ``(name, spec)`` / :class:`Requirement` entries. ``prefer="max"``
    (default) tries the highest satisfying version first; ``"min"``
    tries the lowest, which is useful for minimal-version testing.
    """
    reg = registry if isinstance(registry, Registry) else Registry(registry)
    if isinstance(requirements, Mapping):
        pending = [Requirement.make(name, spec) for name, spec in requirements.items()]
    else:
        pending = [r if isinstance(r, Requirement) else Requirement.make(*r)
                   for r in requirements]
    constraints: dict[str, list[Requirement]] = {}
    chosen: dict[str, Version] = {}
    trail: list[str] = []
    return _resolve(reg, pending, constraints, chosen, trail, prefer)


def _resolve(reg: Registry, pending: list[Requirement], constraints: dict[str, list[Requirement]],
             chosen: dict[str, Version], trail: list[str], prefer: str) -> Solution:
    while pending:
        requirement = pending.pop(0)
        constraints.setdefault(requirement.name, []).append(requirement)
        if requirement.name in chosen:
            version = chosen[requirement.name]
            if not requirement.constraint.allows(version):
                raise ConflictError(requirement.name, constraints[requirement.name],
                                    reg.versions(requirement.name), trail)
            continue
        break
    else:
        return Solution(dict(chosen), {k: list(v) for k, v in constraints.items()})

    name = requirement.name  # type: ignore[possibly-undefined]
    candidates = [v for v in reg.versions(name)
                  if all(r.constraint.allows(v) for r in constraints[name])]
    if prefer == "min":
        candidates.reverse()
    label = f"{name}@{candidates[0]}" if candidates else name
    if not candidates:
        raise ConflictError(name, constraints[name], reg.versions(name), trail + [name])

    last_error: ConflictError | None = None
    for version in candidates:
        attempt_constraints = {k: list(v) for k, v in constraints.items()}
        attempt_chosen = dict(chosen)
        attempt_chosen[name] = version
        attempt_pending = list(pending)
        for dep_name, dep_spec in reg.dependencies(name, version).items():
            attempt_pending.append(Requirement.make(dep_name, dep_spec, source=label))
        try:
            return _resolve(reg, attempt_pending, attempt_constraints, attempt_chosen,
                            trail + [label], prefer)
        except ConflictError as exc:
            if exc.package == name:
                raise
            last_error = exc
            continue
    # Every candidate for this package failed deeper in the graph. The inner
    # conflict is the informative one (it names the actually-blocked package
    # and the requirements that contradict each other), so surface that
    # instead of a vague "no version of <name> works".
    assert last_error is not None
    raise last_error
