"""Deterministic text, DOT, SVG and JSON graphs from real package manifests."""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.manifest import (
    Manifest, ManifestError, load_manifest, parse_lockfile, verify_lockfile,
)


@dataclass(frozen=True)
class GraphNode:
    id: str
    name: str
    version: str | None

    @property
    def label(self) -> str:
        return f"{self.name}@{self.version if self.version is not None else 'unresolved'}"


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    spec: str


@dataclass(frozen=True)
class DependencyGraph:
    root: str
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    cycles: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict:
        return {"root": self.root, "nodes": [vars(node) for node in self.nodes],
                "edges": [vars(edge) for edge in self.edges],
                "cycles": [list(cycle) for cycle in self.cycles]}


def _cycles(nodes, edges) -> tuple[tuple[str, ...], ...]:
    """Report deterministic DFS cycle witnesses without recursive depth limits."""
    adjacency = {node.id: [] for node in nodes}
    for edge in edges:
        adjacency[edge.source].append(edge.target)
    color, found = {}, set()
    for start in sorted(adjacency):
        if color.get(start):
            continue
        path, positions = [start], {start: 0}
        color[start] = 1
        stack = [(start, iter(sorted(adjacency[start])))]
        while stack:
            node, children = stack[-1]
            target = next(children, None)
            if target is None:
                color[node] = 2
                stack.pop()
                positions.pop(node)
                path.pop()
            elif color.get(target) == 1:
                found.add(tuple(path[positions[target]:] + [target]))
            elif not color.get(target):
                color[target] = 1
                positions[target] = len(path)
                path.append(target)
                stack.append((target, iter(sorted(adjacency[target]))))
    return tuple(sorted(found))


def build_graph(project: str | Path) -> DependencyGraph:
    directory = Path(project)
    manifest = load_manifest(directory / "whisper.toml")
    root_id = "@root"
    nodes = {root_id: GraphNode(root_id, manifest.name, manifest.version)}
    edges = [GraphEdge(root_id, name, spec) for name, spec in sorted(manifest.dependencies.items())]
    lock_path = directory / "whisper.lock"
    if lock_path.exists():
        locked = parse_lockfile(lock_path.read_text(encoding="utf-8"))
        names = [package.name for package in locked]
        if len(set(names)) != len(names):
            raise ManifestError(["duplicate package names in whisper.lock"])
        for package in locked:
            problems = Manifest(package.name, package.version, "graph.wh",
                                dependencies=package.dependencies).validate()
            if problems:
                raise ManifestError(problems)
        problems = verify_lockfile(manifest, locked)
        if problems:
            raise ManifestError(problems)
        for package in sorted(locked, key=lambda row: row.name):
            nodes[package.name] = GraphNode(package.name, package.name, package.version)
            edges.extend(GraphEdge(package.name, name, spec)
                         for name, spec in sorted(package.dependencies.items()))
    else:
        nodes.update((name, GraphNode(name, name, None)) for name in manifest.dependencies)
    ordered_nodes = tuple(nodes[key] for key in sorted(nodes))
    ordered_edges = tuple(sorted(edges, key=lambda edge: (edge.source, edge.target, edge.spec)))
    return DependencyGraph(root_id, ordered_nodes, ordered_edges, _cycles(ordered_nodes, ordered_edges))


def render_graph(graph: DependencyGraph, format: str = "text") -> str:
    by_id = {node.id: node for node in graph.nodes}
    if format == "json":
        return json.dumps(graph.to_dict(), indent=2, sort_keys=True) + "\n"
    if format == "text":
        lines = []
        for node in graph.nodes:
            lines.append(node.label)
            lines.extend(f"  -> {by_id[edge.target].label} ({edge.spec})"
                         for edge in graph.edges if edge.source == node.id)
        lines.extend("cycle: " + " -> ".join(by_id[name].label for name in cycle)
                     for cycle in graph.cycles)
        return "\n".join(lines) + "\n"
    if format == "dot":
        lines = ["digraph dependencies {"]
        lines.extend(f"  {json.dumps(node.id)} [label={json.dumps(node.label)}];"
                     for node in graph.nodes)
        lines.extend(f"  {json.dumps(edge.source)} -> {json.dumps(edge.target)} "
                     f"[label={json.dumps(edge.spec)}];" for edge in graph.edges)
        return "\n".join([*lines, "}"]) + "\n"
    if format != "svg":
        raise ValueError(f"unsupported graph format: {format!r}")
    height = max(100, 30 + len(graph.nodes) * 76)
    positions = {node.id: 30 + index * 76 for index, node in enumerate(graph.nodes)}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" viewBox="0 0 760 {height}">',
        '<title>Whisper package dependency graph</title>',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z"/></marker></defs>',
    ]
    for edge in graph.edges:
        start, end = positions[edge.source] + 24, positions[edge.target] + 24
        control_start, control_end = (start - 40, end + 40) if start == end else (start, end)
        parts.append(
            f'<g data-source="{html.escape(edge.source, quote=True)}" '
            f'data-target="{html.escape(edge.target, quote=True)}">'
            f'<path d="M360 {start} C500 {control_start} 500 {control_end} 360 {end}" '
            'fill="none" stroke="#64748b" marker-end="url(#arrow)"/>'
            f'<text x="510" y="{(start + end) / 2}" font-size="12">{html.escape(edge.spec)}</text></g>'
        )
    for node in graph.nodes:
        y = positions[node.id]
        parts.append(
            f'<g data-node="{html.escape(node.id, quote=True)}">'
            f'<rect x="30" y="{y}" width="330" height="48" rx="6" fill="#eef2ff" stroke="#4338ca"/>'
            f'<text x="42" y="{y + 29}" font-family="monospace" font-size="14">'
            f'{html.escape(node.label)}</text></g>'
        )
    return "".join([*parts, "</svg>"]) + "\n"


def cmd_graph(project: str | Path, format: str = "text", output: str | None = None) -> int:
    try:
        rendered = render_graph(build_graph(project), format)
        if output is None:
            print(rendered, end="")
        else:
            path = Path(output)
            path.write_text(rendered, encoding="utf-8")
            print(f"wrote {path}")
    except (OSError, ManifestError, ValueError, KeyError, TypeError) as exc:
        print(f"whisper: dependency graph: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    import pytest
    result = pytest.main([str(ROOT / "tests" / "v10" / "test_whisp_628_dep_graph.py"), "-q"])
    if result == 0:
        print("WHISP628_DEP_GRAPH_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
