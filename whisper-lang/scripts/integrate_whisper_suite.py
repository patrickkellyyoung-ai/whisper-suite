#!/usr/bin/env python3
"""WHISP-712: Whisper Suite integration hook (ATLAS + APEX + WHISPER LANG).

Discovers the three suite components on disk, reports each one's
version and entry points, and emits a single machine-readable suite
manifest that the other components consume:

.. code-block:: json

    {
      "suite": "whisper-suite",
      "schema": 1,
      "components": {
        "atlas":   {"present": true, "version": "0.9.1", "root": "...",
                    "entry_points": [...], "issues": []},
        "apex":    {...},
        "whisper": {"present": true, "version": "1.0.0", ...}
      },
      "links": [{"from": "whisper", "to": "atlas", "kind": "cli-tool", ...}],
      "ready": true
    }

Discovery never executes the other projects: it looks for marker files
and reads versions from ``pyproject.toml`` / ``whisper.toml`` /
``Cargo.toml`` / ``__init__.py`` only. The hook is therefore safe to run
in CI and on a fresh checkout, and it only ever writes inside the
Whisper Lang repository (``dist/whisper_suite.json`` by default).

Usage::

    python scripts/integrate_whisper_suite.py            # human summary
    python scripts/integrate_whisper_suite.py --check    # exit 1 if not ready
    python scripts/integrate_whisper_suite.py --write    # write the manifest
    python scripts/integrate_whisper_suite.py --json
    python scripts/integrate_whisper_suite.py --root .. --out dist/suite.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

SCHEMA = 1
SUITE_NAME = "whisper-suite"
DEFAULT_OUT = Path("dist") / "whisper_suite.json"

_VERSION_IN_TEXT = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.MULTILINE)


class SuiteError(ValueError):
    """The suite cannot be described from the given roots."""


@dataclass(frozen=True)
class ComponentSpec:
    name: str
    markers: tuple[str, ...]
    required: bool = True
    description: str = ""
    version_files: tuple[str, ...] = (
        "pyproject.toml", "whisper.toml", "Cargo.toml", "package.json",
        "__init__.py", "src/__init__.py",
    )

    def matches(self, root: Path) -> bool:
        return any((root / marker).exists() for marker in self.markers)


#: Markers are deliberately specific: a random directory named "apex" does
#: not count, but a real APEX checkout always carries one of these.
DEFAULT_COMPONENTS: tuple[ComponentSpec, ...] = (
    ComponentSpec(
        "atlas",
        markers=("agora_ledger.py", "atlas_manifest.json", "ATLAS.md",
                 "swarm_agora", "mission_control"),
        required=True,
        description="orchestration layer (ledger, mission control, bounties)",
    ),
    ComponentSpec(
        "apex",
        markers=("apex_manifest.json", "apex_cli.py", "APEX.md", "apex"),
        required=True,
        description="autonomous execution layer (tool runs, builds)",
    ),
    ComponentSpec(
        "whisper",
        markers=("whisper.toml", "Cargo.toml", "whisper_lang", "WHISPER_LANG_BLUEPRINT.md"),
        required=True,
        description="Whisper programming language, compiler and stdlib",
    ),
)


@dataclass
class ComponentStatus:
    name: str
    present: bool
    root: str = ""
    version: str = ""
    entry_points: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    description: str = ""
    required: bool = True

    @property
    def ok(self) -> bool:
        return self.present and not self.issues

    def to_dict(self) -> dict:
        return {
            "present": self.present,
            "version": self.version,
            "root": self.root,
            "description": self.description,
            "required": self.required,
            "entry_points": list(self.entry_points),
            "issues": list(self.issues),
        }


def _read_version(root: Path, spec: ComponentSpec) -> str:
    """Best-effort version lookup, never executing project code."""
    for relative in spec.version_files:
        candidate = root / relative
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if candidate.name == "__init__.py":
            match = _VERSION_IN_TEXT.search(text)
            if match:
                return match.group(1)
            continue
        if candidate.suffix in (".toml",):
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                continue
            for section in ("project", "package", "tool", "whisper"):
                table = data.get(section)
                if isinstance(table, dict) and table.get("version"):
                    return str(table["version"])
            continue
        if candidate.name == "package.json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and data.get("version"):
                return str(data["version"])
    return ""


def _entry_points(root: Path, spec: ComponentSpec) -> list[str]:
    """Relative paths of likely runnable entry points that actually exist."""
    candidates = {
        "whisper": ("whisper_lang/cli/main.py", "whisper_lang/__main__.py",
                    "scripts/run_v1_master_checks.py"),
        "atlas": ("atlas.py", "atlas_cli.py", "agora_ledger.py",
                  "runner_cli.py", "swarm_agora/runner_cli.py"),
        "apex": ("apex.py", "apex_cli.py", "apex/main.py", "run_apex.py"),
    }.get(spec.name, ())
    found = []
    for relative in candidates:
        if (root / relative).is_file():
            found.append(relative)
    return sorted(found)


def _links(statuses: Mapping[str, ComponentStatus]) -> list[dict]:
    """Describe how the components hand work to each other."""
    links: list[dict] = []
    whisper = statuses.get("whisper")
    atlas = statuses.get("atlas")
    apex = statuses.get("apex")
    if whisper and atlas and atlas.present:
        links.append({
            "from": "whisper", "to": "atlas", "kind": "cli-tool",
            "detail": "whisper CLI invocations are posted as ATLAS bounty receipts",
            "ready": whisper.present and atlas.ok,
        })
    if whisper and apex and apex.present:
        links.append({
            "from": "whisper", "to": "apex", "kind": "build-target",
            "detail": "APEX compiles and ships .wh applications via whisper ship",
            "ready": whisper.present and apex.ok,
        })
    if atlas and apex and atlas.present and apex.present:
        links.append({
            "from": "apex", "to": "atlas", "kind": "ledger",
            "detail": "APEX execution results are audited in the ATLAS ledger",
            "ready": atlas.ok and apex.ok,
        })
    return links


def discover(roots: Mapping[str, str | Path] | None = None,
             specs: Sequence[ComponentSpec] = DEFAULT_COMPONENTS,
             search_from: str | Path | None = None) -> dict[str, ComponentStatus]:
    """Locate components under explicit roots or sibling directories."""
    roots = {str(k): Path(v) for k, v in (roots or {}).items()}
    base = Path(search_from).resolve() if search_from else Path.cwd().resolve()
    statuses: dict[str, ComponentStatus] = {}
    for spec in specs:
        explicit = roots.get(spec.name)
        candidates: list[Path] = []
        if explicit is not None:
            candidates = [explicit]
        else:
            for pattern in (spec.name, spec.name.upper(), f"{spec.name}_*",
                            f"*{spec.name}*"):
                try:
                    candidates.extend(sorted(base.glob(pattern)))
                except OSError:
                    continue
        root = None
        for candidate in candidates:
            if candidate.is_dir() and spec.matches(candidate):
                root = candidate.resolve()
                break
        if root is None:
            status = ComponentStatus(
                name=spec.name, present=False, description=spec.description,
                required=spec.required,
                issues=[] if not spec.required else [
                    f"{spec.name} not found (looked for {', '.join(spec.markers)})"],
            )
            statuses[spec.name] = status
            continue
        entry_points = _entry_points(root, spec)
        version = _read_version(root, spec)
        issues = []
        if not version:
            issues.append(f"{spec.name}: could not determine a version")
        if not entry_points:
            issues.append(f"{spec.name}: no known entry point found in {root}")
        statuses[spec.name] = ComponentStatus(
            name=spec.name, present=True, root=str(root), version=version,
            entry_points=entry_points, issues=issues, description=spec.description,
            required=spec.required,
        )
    return statuses


def build_manifest(statuses: Mapping[str, ComponentStatus],
                   suite_version: str = "") -> dict:
    """Assemble the suite manifest (deterministic key and list order)."""
    if not statuses:
        raise SuiteError("no components were inspected")
    ordered = {name: statuses[name].to_dict() for name in sorted(statuses)}
    links = _links(statuses)
    required_missing = [name for name, status in sorted(statuses.items())
                        if status.required and not status.present]
    return {
        "suite": SUITE_NAME,
        "schema": SCHEMA,
        "suite_version": suite_version,
        "components": ordered,
        "links": links,
        "missing_required": required_missing,
        "ready": not required_missing and all(
            status.ok or not status.required for status in statuses.values()),
    }


def validate_manifest(manifest: Mapping) -> list[str]:
    """Structural validation used by consumers before trusting a manifest."""
    problems: list[str] = []
    if manifest.get("suite") != SUITE_NAME:
        problems.append(f"suite must be {SUITE_NAME!r}")
    if manifest.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA}")
    components = manifest.get("components")
    if not isinstance(components, dict) or not components:
        problems.append("components must be a non-empty object")
        return problems
    for name, entry in components.items():
        if not isinstance(entry, dict):
            problems.append(f"component {name!r} must be an object")
            continue
        for key in ("present", "version", "entry_points", "issues"):
            if key not in entry:
                problems.append(f"component {name!r} is missing {key!r}")
        if not isinstance(entry.get("entry_points", []), list):
            problems.append(f"component {name!r}: entry_points must be a list")
        if entry.get("present") and not entry.get("version"):
            problems.append(f"component {name!r} is present but has no version")
    if not isinstance(manifest.get("links"), list):
        problems.append("links must be a list")
    if not isinstance(manifest.get("ready"), bool):
        problems.append("ready must be a boolean")
    return problems


def write_manifest(manifest: Mapping, path: str | Path) -> Path:
    """Atomically write the manifest, creating parent directories."""
    problems = validate_manifest(manifest)
    if problems:
        raise SuiteError("refusing to write an invalid manifest: " + "; ".join(problems))
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp",
                                    dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return target


def format_summary(manifest: Mapping) -> str:
    lines = [f"{manifest['suite']} (schema {manifest['schema']})"
             + (f" v{manifest['suite_version']}" if manifest.get("suite_version") else "")]
    for name, entry in manifest["components"].items():
        state = "OK" if entry["present"] and not entry["issues"] else (
            "MISSING" if not entry["present"] else "DEGRADED")
        version = entry["version"] or "-"
        lines.append(f"  {name:<8} {state:<8} v{version}")
        if entry["root"]:
            lines.append(f"           {entry['root']}")
        for issue in entry["issues"]:
            lines.append(f"           ! {issue}")
    lines.append(f"  links: {len(manifest['links'])}")
    lines.append("result: READY" if manifest["ready"]
                 else "result: NOT READY (missing: "
                      + ", ".join(manifest["missing_required"]) + ")")
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="integrate_whisper_suite",
        description="discover ATLAS + APEX + WHISPER LANG and emit a suite manifest")
    parser.add_argument("--root", action="append", default=[],
                        help="component root as NAME=PATH (repeatable)")
    parser.add_argument("--search-from", default=None,
                        help="directory whose children are scanned (default: cwd)")
    parser.add_argument("--suite-version", default="", help="suite version to stamp")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="manifest output path")
    parser.add_argument("--write", action="store_true", help="write the manifest")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 unless every required component is ready")
    parser.add_argument("--json", action="store_true", help="print the manifest as JSON")
    args = parser.parse_args(list(argv) if argv is not None else None)

    roots: dict[str, str] = {}
    for item in args.root:
        name, _, path = item.partition("=")
        if not name or not path:
            print(f"integrate_whisper_suite: --root expects NAME=PATH, got {item!r}",
                  file=sys.stderr)
            return 2
        roots[name.strip()] = path.strip()

    statuses = discover(roots, search_from=args.search_from)
    manifest = build_manifest(statuses, args.suite_version)
    if args.write:
        try:
            target = write_manifest(manifest, args.out)
        except (SuiteError, OSError) as exc:
            print(f"integrate_whisper_suite: {exc}", file=sys.stderr)
            return 2
        if not args.json:
            print(f"wrote {target}")
    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    elif not args.write:
        print(format_summary(manifest))
    if args.check and not manifest["ready"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
