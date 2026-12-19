"""WHISP-664: monorepo workspace support (``[workspace] members = [...]``).

A workspace root ``whisper.toml`` declares members:

    [workspace]
    members = ["crates/*", "apps/cli"]
    exclude = ["crates/skipme"]

Member globs expand over directories containing a valid
``whisper.toml`` manifest; the root package itself joins via ``"."``.
Members that depend on sibling members (by package name in their
``[dependencies]``) build in topological order (deterministic,
cycle-checked).  ``write_workspace_lock`` emits a deterministic JSON
lockfile (member name/version/path + manifest SHA-256) and
``verify_workspace_lock`` detects drift.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from whisper_lang.pkg.manifest import Manifest, parse_manifest

__all__ = [
    "Workspace", "WorkspaceMember", "WorkspaceError", "load_workspace",
    "write_workspace_lock", "verify_workspace_lock",
]


class WorkspaceError(ValueError):
    pass


@dataclass
class WorkspaceMember:
    name: str
    path: Path                 # absolute member directory
    rel_path: str              # posix path relative to the workspace root
    manifest: Manifest
    manifest_sha256: str = ""

    @property
    def dependencies(self) -> dict:
        return dict(self.manifest.dependencies)


@dataclass
class Workspace:
    root: Path
    root_manifest: Optional[Manifest] = None
    members: list = field(default_factory=list)

    def member_names(self) -> list:
        return sorted(m.name for m in self.members)

    def find_member(self, name: str) -> Optional[WorkspaceMember]:
        for m in self.members:
            if m.name == name:
                return m
        return None

    def build_order(self) -> list:
        """Members topologically sorted (dependencies first).

        Edges come from [dependencies] entries naming sibling members;
        external dependencies are ignored.  Ties break by member name
        for determinism.  Raises WorkspaceError naming the cycle.
        """
        by_name = {m.name: m for m in self.members}
        deps = {m.name: sorted(d for d in m.manifest.dependencies if d in by_name)
                for m in self.members}
        order: list = []
        state: dict = {}   # name -> "visiting" | "done"

        def visit(name, stack):
            mark = state.get(name)
            if mark == "done":
                return
            if mark == "visiting":
                cycle = stack[stack.index(name):] + [name]
                raise WorkspaceError(
                    "dependency cycle among workspace members: " + " -> ".join(cycle))
            state[name] = "visiting"
            for dep in deps[name]:
                visit(dep, stack + [name])
            state[name] = "done"
            order.append(by_name[name])

        for name in sorted(by_name):
            visit(name, [])
        return order


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _expand_members(root: Path, patterns: list, exclude: list) -> list:
    resolved: list = []
    seen: set = set()
    root_resolved = root.resolve()
    for pattern in patterns:
        candidates = []
        if any(ch in pattern for ch in "*?["):
            candidates = sorted(p for p in root.glob(pattern) if p.is_dir())
        else:
            candidates = [root / pattern]
        for candidate in candidates:
            # Compare resolved paths: `a/../../b` is lexically "inside" but
            # resolves outside the workspace, so is_relative_to alone is unsafe.
            if not candidate.resolve().is_relative_to(root_resolved):
                raise WorkspaceError(
                    f"workspace member {pattern!r} escapes the workspace root")
            rel = candidate.resolve().relative_to(root_resolved).as_posix()
            key = rel
            if key in seen:
                continue
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(candidate.name, pat)
                   for pat in exclude):
                continue
            seen.add(key)
            resolved.append((candidate, rel))
    return resolved


def load_workspace(root: Union[str, Path]) -> Workspace:
    """Load and validate the workspace rooted at `root` (a directory
    containing whisper.toml with a [workspace] table)."""
    base = Path(root).resolve()
    manifest_path = base / "whisper.toml"
    if not manifest_path.is_file():
        raise WorkspaceError(f"no whisper.toml at workspace root {base}")
    try:
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise WorkspaceError(f"invalid TOML in {manifest_path}: {exc}") from exc
    ws = data.get("workspace")
    if not isinstance(ws, dict):
        raise WorkspaceError(
            f"{manifest_path} has no [workspace] table; "
            "load_workspace expects a workspace root manifest")
    patterns = ws.get("members")
    if not isinstance(patterns, list) or not patterns:
        raise WorkspaceError("[workspace] members must be a non-empty list")
    exclude = ws.get("exclude") or []
    if not isinstance(exclude, list):
        raise WorkspaceError("[workspace] exclude must be a list")

    root_manifest: Optional[Manifest] = None
    if isinstance(data.get("package"), dict):
        root_manifest = parse_manifest(manifest_path.read_text(encoding="utf-8"))

    members: list = []
    by_name: dict = {}
    for path, rel in _expand_members(base, [str(p) for p in patterns],
                                     [str(p) for p in exclude]):
        mpath = path / "whisper.toml"
        if not path.is_dir():
            raise WorkspaceError(f"workspace member directory missing: {rel}")
        if not mpath.is_file():
            raise WorkspaceError(
                f"workspace member {rel!r} has no whisper.toml manifest")
        mdata = tomllib.loads(mpath.read_text(encoding="utf-8"))
        if isinstance(mdata.get("workspace"), dict) and path != base:
            raise WorkspaceError(
                f"member {rel!r} declares its own [workspace] (nested "
                "workspaces are not supported)")
        manifest = parse_manifest(mpath.read_text(encoding="utf-8"))
        if manifest.name in by_name:
            raise WorkspaceError(
                f"duplicate workspace member name {manifest.name!r} "
                f"({by_name[manifest.name].rel_path} and {rel})")
        member = WorkspaceMember(manifest.name, path, rel, manifest,
                                 _sha256(mpath))
        by_name[manifest.name] = member
        members.append(member)
    return Workspace(root=base, root_manifest=root_manifest, members=members)


def write_workspace_lock(workspace: Workspace, path: Union[str, Path]) -> str:
    """Deterministic lockfile: build order, versions, manifest hashes."""
    payload = {
        "format": "whisp-workspace-lock-v1",
        "members": [
            {
                "name": m.name,
                "version": m.manifest.version,
                "path": m.rel_path,
                "manifest_sha256": _sha256(m.path / "whisper.toml"),
                "dependencies": sorted(m.manifest.dependencies),
            }
            for m in workspace.build_order()
        ],
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return str(p)


def verify_workspace_lock(workspace: Workspace, path: Union[str, Path]) -> list:
    """Return a list of drift descriptions ([] == lockfile is current)."""
    p = Path(path)
    if not p.is_file():
        return [f"lockfile missing: {p}"]
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"lockfile unreadable: {exc}"]
    if payload.get("format") != "whisp-workspace-lock-v1":
        return ["lockfile has wrong format marker"]
    locked = {e["name"]: e for e in payload.get("members", [])}
    problems: list = []
    current = {m.name: m for m in workspace.members}
    for name, member in current.items():
        entry = locked.get(name)
        if entry is None:
            problems.append(f"member {name!r} missing from lockfile")
            continue
        digest = _sha256(member.path / "whisper.toml")
        if entry.get("manifest_sha256") != digest:
            problems.append(f"member {name!r} manifest changed since lock")
        if entry.get("version") != member.manifest.version:
            problems.append(
                f"member {name!r} version drift: lock={entry.get('version')} "
                f"manifest={member.manifest.version}")
        if entry.get("path") != member.rel_path:
            problems.append(f"member {name!r} path drift")
    for name in locked:
        if name not in current:
            problems.append(f"lockfile lists unknown member {name!r}")
    return problems
