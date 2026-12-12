"""APEX-053: file/module dependency graph with edit impact sets.

Builds a directed graph over a repository's Python (and Rust module)
files from real import/reference statements:

* Python ``import a.b`` / ``from a.b import c`` / relative imports are
  resolved against the scanned root's package layout to concrete
  files; third-party/stdlib imports are recorded as *unresolved*
  externals, never as fake edges.
* Rust ``mod foo;`` declarations and ``use crate::...`` / ``super::``
  paths resolve to sibling/module files on a best-effort basis.

Queries answer the questions an edit workflow needs:

* ``dependencies(f)``   - files `f` directly imports;
* ``dependents(f)``     - files that directly import `f`;
* ``impact_set(f)``     - every transitive dependent of `f` (the files
  an edit to `f` can break), cycle-safe, optionally depth-limited;
* ``topo_order()``      - dependencies-first build order, with cycles
  reported explicitly instead of silently truncated.

Symbol-level precision: edges remember which imported names they carry
(``from pkg.c import thing`` records ``thing`` on the a->c edge).
Unparseable files are recorded in ``parse_errors`` and contribute
only their path as an isolated node - the graph build never crashes
on a broken file mid-edit.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {"target", "venv", ".venv", "node_modules", ".git", "__pycache__"}


class DependencyGraphError(ValueError):
    """Invalid graph operation (unknown node, cyclic topo order, ...)."""


class CycleError(DependencyGraphError):
    """topo_order() found a dependency cycle."""

    def __init__(self, cycle: list[str]):
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle))


@dataclass
class FileNode:
    path: str  # posix path relative to the scanned root
    language: str  # "python" | "rust"
    symbols: set[str] = field(default_factory=set)  # top-level defs (python)


class DependencyGraph:
    """Directed import graph: edge A -> B means 'A depends on B'."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.nodes: dict[str, FileNode] = {}
        # edges[src][dst] = set of imported symbol names carried by the edge
        self.edges: dict[str, dict[str, set[str]]] = {}
        self._dependents: dict[str, set[str]] = {}
        self.unresolved: dict[str, set[str]] = {}  # file -> external module names
        self.parse_errors: dict[str, str] = {}

    # -- construction ---------------------------------------------------------
    @classmethod
    def build(cls, root: str | Path, *, include_rust: bool = True) -> "DependencyGraph":
        graph = cls(root)
        files = graph._discover_files(include_rust=include_rust)
        if include_rust:
            graph._index_rust(files)
        for path in files:
            rel = path.relative_to(graph.root).as_posix()
            if path.suffix == ".py":
                graph._add_python_file(path, rel)
            elif path.suffix == ".rs":
                graph._add_rust_file(path, rel)
        graph._rebuild_dependents()
        return graph

    def _discover_files(self, *, include_rust: bool) -> list[Path]:
        suffixes = {".py"} | ({".rs"} if include_rust else set())
        found = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and p.suffix in suffixes:
                if any(part in SKIP_DIRS for part in p.relative_to(self.root).parts):
                    continue
                found.append(p)
        return found

    def _add_edge(self, src: str, dst: str, symbols: set[str] | None = None) -> None:
        if src == dst:
            return
        self.edges.setdefault(src, {}).setdefault(dst, set()).update(symbols or set())

    def _rebuild_dependents(self) -> None:
        self._dependents = {name: set() for name in self.nodes}
        for src, dsts in self.edges.items():
            for dst in dsts:
                self._dependents.setdefault(dst, set()).add(src)

    # -- Python resolution ------------------------------------------------------
    def _module_to_path(self, dotted: str) -> str | None:
        parts = dotted.split(".")
        candidates = [
            "/".join(parts) + ".py",
            "/".join(parts) + "/__init__.py",
        ]
        for cand in candidates:
            if cand in self.nodes or (self.root / cand).is_file():
                return cand
        return None

    def _add_python_file(self, path: Path, rel: str) -> None:
        node = FileNode(path=rel, language="python")
        self.nodes[rel] = node
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError as exc:
            self.parse_errors[rel] = f"{exc.msg} (line {exc.lineno})"
            return
        # The containing package: pkg/a.py -> [pkg]; pkg/__init__.py -> [pkg].
        package_parts = rel[:-3].split("/")  # strip .py
        package_parts = package_parts[:-1]
        for child in ast.walk(tree):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                node.symbols.add(child.name)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    self._resolve_import(rel, alias.name, alias.asname, package_parts)
            elif isinstance(child, ast.ImportFrom):
                module = child.module or ""
                base = self._resolve_relative(module, child.level or 0, package_parts)
                symbols = {a.name for a in child.names if a.name != "*"}
                if base:
                    target = self._module_to_path(base)
                    if target:
                        self._add_edge(rel, target, symbols)
                        continue
                    # from pkg import submodule -> pkg/submodule.py
                    joined = f"{base}.{next(iter(symbols))}" if len(symbols) == 1 else base
                    target = self._module_to_path(joined)
                    if target:
                        self._add_edge(rel, target, symbols)
                        continue
                self.unresolved.setdefault(rel, set()).add(base or module or ".")

    def _resolve_relative(self, module: str, level: int, package_parts: list[str]) -> str:
        if level == 0:
            return module
        base_parts = package_parts[: max(0, len(package_parts) - (level - 1))]
        joined = ".".join([*base_parts, module] if module else base_parts)
        return joined

    def _resolve_import(self, rel: str, dotted: str, _asname: str | None, _pkg: list[str]) -> None:
        target = self._module_to_path(dotted)
        if target:
            self._add_edge(rel, target)
        else:
            # Try the longest resolvable parent package (import a.b.c
            # where only a exists locally still depends on a).
            parts = dotted.split(".")
            for cut in range(len(parts) - 1, 0, -1):
                target = self._module_to_path(".".join(parts[:cut]))
                if target:
                    self._add_edge(rel, target)
                    return
            self.unresolved.setdefault(rel, set()).add(dotted)

    # -- Rust resolution (best-effort mod/use edges) ------------------------------
    _RUST_MOD_RE = re.compile(r"(?m)^\s*(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
    _RUST_USE_RE = re.compile(r"(?m)^\s*use\s+((?:crate|self|super)(?:::[\w]+)+)\s*(?:as\s+\w+)?\s*;")

    def _index_rust(self, files: list[Path]) -> None:
        for path in files:
            if path.suffix == ".rs":
                rel = path.relative_to(self.root).as_posix()
                self.nodes.setdefault(rel, FileNode(path=rel, language="rust"))

    def _rust_candidate(self, from_rel: str, mod_path: str) -> str | None:
        parts = mod_path.split("::")
        from_dir = Path(from_rel).parent.as_posix()
        if parts and parts[0] == "crate":
            parts = parts[1:]
        elif parts and parts[0] == "super":
            base = from_dir.split("/")[:-1] if from_dir not in ("", ".") else []
            parts = [*base, *parts[1:]]
        elif parts and parts[0] == "self":
            base = [] if from_dir in ("", ".") else from_dir.split("/")
            parts = [*base, *parts[1:]]
        elif "::" not in mod_path:
            # Plain `mod foo;` declaration: sibling of the declaring file.
            base = [] if from_dir in ("", ".") else from_dir.split("/")
            parts = [*base, *parts]
        # else: multi-segment path without prefix - treat as root-relative.
        for cut in range(len(parts), 0, -1):
            for cand in ("/".join(parts[:cut]) + ".rs", "/".join(parts[:cut]) + "/mod.rs"):
                if cand in self.nodes:
                    return cand
        # Suffix fallback: crate root may be a subdirectory of the scan
        # root (e.g. src/ or rs/), so `crate::b` may live at rs/b.rs.
        for cut in range(len(parts), 0, -1):
            for cand in ("/".join(parts[:cut]) + ".rs", "/".join(parts[:cut]) + "/mod.rs"):
                hits = sorted(n for n in self.nodes if n.endswith("/" + cand))
                if hits:
                    return hits[0]
        return None

    def _add_rust_file(self, path: Path, rel: str) -> None:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in self._RUST_MOD_RE.finditer(text):
            target = self._rust_candidate(rel, m.group(1))
            if target:
                self._add_edge(rel, target)
        for m in self._RUST_USE_RE.finditer(text):
            target = self._rust_candidate(rel, m.group(1))
            if target:
                self._add_edge(rel, target)

    # -- queries ------------------------------------------------------------------
    def _require(self, rel: str) -> str:
        rel = Path(rel).as_posix()
        if rel not in self.nodes:
            raise DependencyGraphError(f"unknown file in graph: {rel!r}")
        return rel

    def dependencies(self, rel: str) -> list[str]:
        """Direct imports of `rel` (sorted)."""
        return sorted(self.edges.get(self._require(rel), {}))

    def dependents(self, rel: str) -> list[str]:
        """Files that directly import `rel` (sorted)."""
        return sorted(self._dependents.get(self._require(rel), set()))

    def imported_symbols(self, src: str, dst: str) -> set[str]:
        return set(self.edges.get(src, {}).get(dst, set()))

    def impact_set(self, rel: str, *, max_depth: int | None = None) -> set[str]:
        """All transitive dependents of `rel` (edit blast radius).

        Cycle-safe BFS over reverse edges; `max_depth` limits hops
        (1 = direct dependents only).
        """
        start = self._require(rel)
        seen: set[str] = set()
        frontier = {start}
        depth = 0
        while frontier:
            if max_depth is not None and depth >= max_depth:
                break
            nxt: set[str] = set()
            for node in frontier:
                for dep in self._dependents.get(node, set()):
                    if dep not in seen and dep != start:
                        seen.add(dep)
                        nxt.add(dep)
            frontier = nxt
            depth += 1
        return seen

    def dependency_closure(self, rel: str) -> set[str]:
        """All transitive dependencies of `rel` (cycle-safe)."""
        start = self._require(rel)
        seen: set[str] = set()
        stack = list(self.edges.get(start, {}))
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(self.edges.get(node, {}))
        seen.discard(start)  # a cycle back to the start is not a dependency of itself
        return seen

    def topo_order(self) -> list[str]:
        """Dependencies-first order over all nodes (deterministic).

        Raises CycleError naming an actual cycle when the graph is
        cyclic instead of returning a silently truncated order.
        """
        indeg = {name: 0 for name in self.nodes}
        for src, dsts in self.edges.items():
            for dst in dsts:
                if dst in indeg:
                    indeg[dst] += 1
        # Kahn on reversed direction: emit leaves (no dependencies) first.
        remaining_deps = {name: set(self.edges.get(name, {})) for name in self.nodes}
        ready = sorted(n for n, deps in remaining_deps.items() if not deps)
        order: list[str] = []
        queue = deque(ready)
        queued = set(ready)
        dependents_map = self._dependents
        while queue:
            node = queue.popleft()
            order.append(node)
            for dep in sorted(dependents_map.get(node, set())):
                remaining_deps[dep].discard(node)
                if not remaining_deps[dep] and dep not in queued:
                    queued.add(dep)
                    queue.append(dep)
        if len(order) != len(self.nodes):
            stuck = sorted(set(self.nodes) - set(order))
            cycle = self._find_cycle(stuck)
            raise CycleError(cycle or stuck)
        return order

    def _find_cycle(self, nodes: list[str]) -> list[str]:
        """Locate one concrete cycle among `nodes` via DFS colors."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {n: WHITE for n in nodes}
        stack: list[str] = []

        def dfs(u: str) -> list[str] | None:
            color[u] = GRAY
            stack.append(u)
            for v in sorted(self.edges.get(u, {})):
                if v not in color:
                    continue
                if color[v] == GRAY:
                    return stack[stack.index(v):] + [v]
                if color[v] == WHITE:
                    found = dfs(v)
                    if found:
                        return found
            stack.pop()
            color[u] = BLACK
            return None

        for n in nodes:
            if color[n] == WHITE:
                found = dfs(n)
                if found:
                    return found
        return list(nodes)

    def stats(self) -> dict:
        return {
            "root": str(self.root),
            "files": len(self.nodes),
            "edges": sum(len(v) for v in self.edges.values()),
            "python_files": sum(1 for n in self.nodes.values() if n.language == "python"),
            "rust_files": sum(1 for n in self.nodes.values() if n.language == "rust"),
            "unresolved_imports": sum(len(v) for v in self.unresolved.values()),
            "parse_errors": len(self.parse_errors),
        }

    def to_dict(self) -> dict:
        return {
            "stats": self.stats(),
            "edges": {s: {d: sorted(syms) for d, syms in sorted(ds.items())}
                      for s, ds in sorted(self.edges.items())},
            "unresolved": {k: sorted(v) for k, v in sorted(self.unresolved.items())},
            "parse_errors": dict(sorted(self.parse_errors.items())),
        }


def build_graph(root: str | Path, *, include_rust: bool = True) -> DependencyGraph:
    return DependencyGraph.build(root, include_rust=include_rust)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = argv[0] if argv else "."
    graph = DependencyGraph.build(root)
    print(json.dumps(graph.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CycleError",
    "DependencyGraph",
    "DependencyGraphError",
    "FileNode",
    "build_graph",
]
