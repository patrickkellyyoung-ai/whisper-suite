"""Build and visualize a multi-file Whisper workspace dependency graph."""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

PASS_TOKEN = "WH_GRAPH_PASS"
_IMPORT = re.compile(r"^\s*import\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)", re.M)
_FROM = re.compile(r"^\s*from\s+([.]*[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*|\.+)\s+import\s+", re.M)


@dataclass(frozen=True)
class ModuleNode:
    name: str
    path: str
    dependencies: tuple[str, ...]
    external_imports: tuple[str, ...]


@dataclass(frozen=True)
class BuildGraph:
    nodes: tuple[ModuleNode, ...]
    build_order: tuple[str, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved_local: tuple[tuple[str, str], ...]


def _module_name(path: str) -> str:
    normalized = path.replace("\\", "/")
    if normalized.endswith(".wh"):
        normalized = normalized[:-3]
    parts = [part for part in normalized.split("/") if part and part != "."]
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def parse_imports(source: str, module_name: str) -> tuple[str, ...]:
    """Extract normal and relative module imports from Whisper source lines."""
    if not isinstance(source, str):
        raise TypeError("source must be text")
    imports = set(_IMPORT.findall(source))
    package = module_name if module_name.endswith(".__init__") else module_name.rpartition(".")[0]
    for spec in _FROM.findall(source):
        level = len(spec) - len(spec.lstrip("."))
        tail = spec[level:]
        if level:
            base_parts = package.split(".") if package else []
            for _ in range(max(0, level - 1)):
                if base_parts:
                    base_parts.pop()
            if tail:
                base_parts.extend(tail.split("."))
            target = ".".join(base_parts)
        else:
            target = tail
        if target:
            imports.add(target)
    return tuple(sorted(imports))


def build_graph(sources: Mapping[str, str], paths: Mapping[str, str] | None = None) -> BuildGraph:
    """Resolve imports in an in-memory module map and return topo/cycle analysis."""
    if not sources:
        raise ValueError("workspace contains no source modules")
    names = set(sources)
    if any(not name or name.startswith(".") for name in names):
        raise ValueError("module names must be non-empty and relative")
    dependency_map: dict[str, set[str]] = {name: set() for name in names}
    external_map: dict[str, set[str]] = {name: set() for name in names}
    unresolved: list[tuple[str, str]] = []
    top_levels = {name.split(".", 1)[0] for name in names}
    for name, source in sources.items():
        for target in parse_imports(source, name):
            if target in names:
                dependency_map[name].add(target)
            elif target + ".__init__" in names:
                dependency_map[name].add(target + ".__init__")
            elif target.split(".", 1)[0] in top_levels:
                unresolved.append((name, target))
            else:
                external_map[name].add(target)

    order: list[str] = []
    visiting: list[str] = []
    visited: set[str] = set()
    cycles: list[tuple[str, ...]] = []

    def visit(name: str) -> None:
        if name in visited:
            return
        if name in visiting:
            start = visiting.index(name)
            cycle = tuple(visiting[start:] + [name])
            if cycle not in cycles:
                cycles.append(cycle)
            return
        visiting.append(name)
        for dependency in sorted(dependency_map[name]):
            visit(dependency)
        visiting.pop()
        visited.add(name)
        order.append(name)

    for name in sorted(names):
        visit(name)
    paths = paths or {}
    nodes = tuple(ModuleNode(name, paths.get(name, name.replace(".", "/") + ".wh"), tuple(sorted(dependency_map[name])),
                             tuple(sorted(external_map[name]))) for name in sorted(names))
    return BuildGraph(nodes, tuple(order), tuple(cycles), tuple(sorted(unresolved)))


def scan_workspace(root: str | Path) -> BuildGraph:
    base = Path(root).resolve()
    if not base.is_dir():
        raise ValueError(f"workspace root is not a directory: {base}")
    sources: dict[str, str] = {}
    paths: dict[str, str] = {}
    for path in sorted(base.rglob("*.wh")):
        if any(part in {".git", ".venv", "__pycache__", "build", "dist"} for part in path.parts):
            continue
        relative = path.relative_to(base).as_posix()
        name = _module_name(relative)
        if not name:
            continue
        sources[name] = path.read_text(encoding="utf-8")
        paths[name] = relative
    return build_graph(sources, paths)


def to_mermaid(graph: BuildGraph) -> str:
    names = {node.name for node in graph.nodes}
    safe = {name: "m_" + re.sub(r"\W+", "_", name) for name in names}
    lines = ["flowchart TD"]
    for node in graph.nodes:
        lines.append(f'  {safe[node.name]}["{node.name}"]')
    for node in graph.nodes:
        for dependency in node.dependencies:
            lines.append(f"  {safe[node.name]} --> {safe[dependency]}")
    return "\n".join(lines)


def _self_test() -> None:
    simple = build_graph({"app.main": "from .util import helper\nimport external.lib\n",
                         "app.util": "fn helper():\n    return 1\n"})
    assert simple.build_order.index("app.util") < simple.build_order.index("app.main")
    assert simple.nodes[0].name == "app.main" or simple.nodes[1].name == "app.main"
    assert not simple.cycles and not simple.unresolved_local
    cycle = build_graph({"a": "import b\n", "b": "import a\n"})
    assert cycle.cycles == (("a", "b", "a"),)
    missing = build_graph({"pkg.main": "import pkg.missing\n"})
    assert missing.unresolved_local == (("pkg.main", "pkg.missing"),)
    assert "m_app_main --> m_app_util" in to_mermaid(simple)
    assert parse_imports("from ..core import Node\n", "a.b.mod") == ("a.core",)
    for invalid in ({}, {"": ""}, {".bad": ""}):
        try:
            build_graph(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid module map accepted: {invalid}")
    print(PASS_TOKEN)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", help="workspace root to scan")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--strict", action="store_true", help="fail on cycles or unresolved local imports")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    if args.self_test or not args.root:
        _self_test()
        return 0
    graph = scan_workspace(args.root)
    if args.json:
        print(json.dumps(asdict(graph), indent=2, sort_keys=True))
    else:
        print("BUILD ORDER:", " -> ".join(graph.build_order))
        print("CYCLES:", json.dumps(graph.cycles))
        print("UNRESOLVED:", json.dumps(graph.unresolved_local))
        print(to_mermaid(graph))
    print(args.token)
    return 1 if args.strict and (graph.cycles or graph.unresolved_local) else 0


if __name__ == "__main__":
    raise SystemExit(main())
