"""WHISP-103: package manifest (`whisper.toml`) & lockfile spec.

Parses and validates ``whisper.toml`` manifests — package name, strict
semver version, entry target, kind, [targets], and dependency version
specs (exact / caret / tilde / comparator sets) — and resolves
dependencies against an in-memory registry into a *deterministic*
``whisper.lock`` (sorted entries, no timestamps: identical inputs
produce byte-identical lockfiles). ``verify_lockfile`` re-checks a
lockfile against the manifest so spec drift is detected, not ignored.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$")


class ManifestError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("invalid whisper.toml: " + "; ".join(self.problems))


def parse_semver(text: str) -> tuple[tuple[int, int, int], tuple]:
    """Parse strict semver -> ((major,minor,patch), prerelease_key). Raises ValueError."""
    m = _SEMVER_RE.match(str(text).strip())
    if not m:
        raise ValueError(f"invalid semver {text!r} (expected MAJOR.MINOR.PATCH[-pre][+build])")
    core = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    pre = m.group(4)
    if pre is None:
        pre_key: tuple = ()  # release > any prerelease (compare via sentinel below)
    else:
        parts = []
        for ident in pre.split("."):
            parts.append((0, int(ident), "") if ident.isdigit() else (1, 0, ident))
        pre_key = tuple(parts)
    return core, pre_key


def semver_key(text: str):
    core, pre = parse_semver(text)
    # A release (pre == ()) sorts AFTER prereleases of the same core.
    return (core, (1,) if pre == () else (0, pre))


def _satisfies_one(version: str, spec: str) -> bool:
    spec = spec.strip()
    vkey = semver_key(version)
    if spec.startswith("^"):
        base = spec[1:].strip()
        (maj, min_, patch), _ = parse_semver(base)
        if vkey < semver_key(base):
            return False
        if maj > 0:
            return version.split(".")[0] == str(maj) if False else parse_semver(version)[0][0] == maj
        if min_ > 0:
            return parse_semver(version)[0][:2] == (0, min_)
        return parse_semver(version)[0] == (0, 0, patch)
    if spec.startswith("~"):
        base = spec[1:].strip()
        (maj, min_, _patch), _ = parse_semver(base)
        return parse_semver(version)[0][:2] == (maj, min_) and vkey >= semver_key(base)
    for op in (">=", "<=", "!=", ">", "<", "="):
        if spec.startswith(op):
            other = semver_key(spec[len(op):].strip())
            return {">=": vkey >= other, "<=": vkey <= other, "!=": vkey != other,
                    ">": vkey > other, "<": vkey < other, "=": vkey == other}[op]
    return vkey == semver_key(spec)  # bare version = exact


def satisfies(version: str, spec: str) -> bool:
    """True iff ``version`` satisfies every comma-separated clause of ``spec``."""
    return all(_satisfies_one(version, clause) for clause in str(spec).split(",") if clause.strip())


def validate_version_spec(spec: str) -> str | None:
    """Return an error string, or None if the spec parses."""
    if not isinstance(spec, str) or not spec.strip():
        return "empty version spec"
    for clause in spec.split(","):
        clause = clause.strip()
        base = clause[1:].strip() if clause[:1] in "^~" else clause
        for op in (">=", "<=", "!=", ">", "<", "="):
            if base.startswith(op):
                base = base[len(op):].strip()
                break
        try:
            parse_semver(base)
        except ValueError as exc:
            return f"bad version spec {spec!r}: {exc}"
    return None


@dataclass
class Manifest:
    name: str
    version: str
    entry: str
    kind: str = "console"
    targets: dict[str, str] = field(default_factory=dict)
    dependencies: dict[str, str] = field(default_factory=dict)

    def validate(self) -> list[str]:
        problems: list[str] = []
        if not _NAME_RE.match(self.name or ""):
            problems.append(f"package.name {self.name!r} must match [a-z][a-z0-9_-]*")
        try:
            parse_semver(self.version)
        except ValueError as exc:
            problems.append(f"package.version: {exc}")
        if self.kind not in ("console", "library"):
            problems.append(f"package.kind {self.kind!r} must be console or library")
        if not self.entry or not str(self.entry).endswith(".wh"):
            problems.append(f"package.entry {self.entry!r} must be a .wh path")
        for dep, spec in self.dependencies.items():
            if not _NAME_RE.match(dep):
                problems.append(f"dependency name {dep!r} is invalid")
            err = validate_version_spec(spec)
            if err:
                problems.append(f"dependency {dep!r}: {err}")
        for tname, tentry in self.targets.items():
            if not _NAME_RE.match(tname):
                problems.append(f"target name {tname!r} is invalid")
            if not str(tentry).endswith(".wh"):
                problems.append(f"target {tname!r} entry {tentry!r} must be a .wh path")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {"package": {"name": self.name, "version": self.version,
                            "entry": self.entry, "kind": self.kind},
                "targets": dict(self.targets),
                "dependencies": dict(self.dependencies)}


def parse_manifest(text: str) -> Manifest:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError([f"TOML parse error: {exc}"]) from exc
    pkg = data.get("package")
    if not isinstance(pkg, dict):
        raise ManifestError(["missing [package] table in whisper.toml"])
    manifest = Manifest(
        name=str(pkg.get("name", "")), version=str(pkg.get("version", "")),
        entry=str(pkg.get("entry", "")), kind=str(pkg.get("kind", "console")),
        targets={str(k): str(v) for k, v in (data.get("targets") or {}).items()},
        dependencies={str(k): str(v) for k, v in (data.get("dependencies") or {}).items()},
    )
    problems = manifest.validate()
    if problems:
        raise ManifestError(problems)
    return manifest


def load_manifest(path: str | Path) -> Manifest:
    return parse_manifest(Path(path).read_text(encoding="utf-8"))


# --- lockfile ---------------------------------------------------------------------

@dataclass
class LockedPackage:
    name: str
    version: str
    dependencies: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version,
                "dependencies": dict(self.dependencies)}


class ResolutionError(ManifestError):
    pass


def resolve_dependencies(manifest: Manifest,
                         registry: dict[str, dict[str, dict[str, str]]]) -> list[LockedPackage]:
    """Pick the highest satisfying version per package (transitively).

    ``registry``: {name: {version: {dep: spec}}}. Deterministic: packages
    are processed sorted, highest satisfying version wins, conflicts
    (incompatible specs on the same package) are errors.
    """
    specs: dict[str, list[str]] = {}
    for dep, spec in manifest.dependencies.items():
        specs.setdefault(dep, []).append(spec)
    locked: dict[str, LockedPackage] = {}
    queue = sorted(specs)
    while queue:
        name = queue.pop(0)
        if name in locked:
            continue
        candidates = registry.get(name)
        if not candidates:
            raise ResolutionError([f"dependency {name!r} not found in registry"])
        ok_versions = [v for v in candidates
                       if all(satisfies(v, s) for s in specs[name])]
        if not ok_versions:
            raise ResolutionError(
                [f"no version of {name!r} satisfies {specs[name]} (available: {sorted(candidates)})"])
        # Build metadata has equal precedence; break ties for reproducible locks.
        best = max(ok_versions, key=lambda version: (semver_key(version), version))
        deps = dict(candidates[best])
        locked[name] = LockedPackage(name=name, version=best, dependencies=deps)
        for dep, spec in sorted(deps.items()):
            specs.setdefault(dep, []).append(spec)
            if dep in locked:
                if not satisfies(locked[dep].version, spec):
                    raise ResolutionError(
                        [f"conflicting specs for {dep!r}: locked {locked[dep].version} "
                         f"does not satisfy {spec!r}"])
            elif dep not in queue:
                queue.append(dep)
        queue.sort()
    return [locked[k] for k in sorted(locked)]


def render_lockfile(packages: list[LockedPackage]) -> str:
    """Deterministic whisper.lock text (sorted, no timestamps)."""
    lines = ["# whisper.lock — generated by whisper pkg (deterministic, do not edit by hand)"]
    for pkg in sorted(packages, key=lambda p: p.name):
        lines += ["", "[[package]]", f'name = "{pkg.name}"', f'version = "{pkg.version}"']
        if pkg.dependencies:
            lines.append("[package.dependencies]")
            for dep, spec in sorted(pkg.dependencies.items()):
                lines.append(f'{dep} = "{spec}"')
    return "\n".join(lines) + "\n"


def parse_lockfile(text: str) -> list[LockedPackage]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ManifestError([f"lockfile parse error: {exc}"]) from exc
    out = []
    for entry in data.get("package", []):
        out.append(LockedPackage(name=str(entry["name"]), version=str(entry["version"]),
                                 dependencies={str(k): str(v) for k, v in
                                               (entry.get("dependencies") or {}).items()}))
    return out


def verify_lockfile(manifest: Manifest, locked: list[LockedPackage]) -> list[str]:
    """Problems where the lockfile no longer satisfies the manifest (drift)."""
    problems: list[str] = []
    by_name = {p.name: p for p in locked}
    for dep, spec in manifest.dependencies.items():
        entry = by_name.get(dep)
        if entry is None:
            problems.append(f"missing locked package {dep!r}")
        elif not satisfies(entry.version, spec):
            problems.append(f"locked {dep} {entry.version} does not satisfy spec {spec!r}")
    for pkg in locked:
        for dep, spec in pkg.dependencies.items():
            dep_entry = by_name.get(dep)
            if dep_entry is None:
                problems.append(f"{pkg.name} depends on unlocked {dep!r}")
            elif not satisfies(dep_entry.version, spec):
                problems.append(f"locked {dep} {dep_entry.version} does not satisfy "
                                f"{pkg.name}'s spec {spec!r}")
    return problems


def write_lockfile(path: str | Path, packages: list[LockedPackage]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_lockfile(packages), encoding="utf-8")
    return out
