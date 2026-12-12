"""Directed task graph: cycle rejection and parallelizable topological layers."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.contracts import ApexError


class CycleError(ApexError):
    def __init__(self, nodes: list[str]):
        self.nodes = list(nodes)
        super().__init__("cycle", "task graph contains a cycle: " + " -> ".join(nodes))


class TaskDag:
    def __init__(self):
        self._nodes: set[str] = set()
        self._edges: dict[str, set[str]] = {}
        self._preds: dict[str, set[str]] = {}

    def add_task(self, task_id: str) -> None:
        if not task_id:
            raise ApexError("malformed", "empty task id")
        self._nodes.add(task_id)
        self._edges.setdefault(task_id, set())
        self._preds.setdefault(task_id, set())

    def add_dependency(self, before: str, after: str) -> None:
        """`after` cannot start until `before` is done."""
        self.add_task(before)
        self.add_task(after)
        if before == after:
            raise CycleError([before, after])
        self._edges[before].add(after)
        self._preds[after].add(before)
        cycle = self._cycle_path()
        if cycle:
            self._edges[before].discard(after)
            self._preds[after].discard(before)
            raise CycleError(cycle)

    def _has_cycle(self) -> bool:
        return self._cycle_path() != []

    def _cycle_path(self) -> list[str]:
        color: dict[str, int] = {n: 0 for n in self._nodes}
        parent: dict[str, str | None] = {n: None for n in self._nodes}

        def walk(node: str) -> list[str]:
            color[node] = 1
            for nxt in self._edges.get(node, ()):
                if color[nxt] == 1:
                    path = [nxt, node]
                    cur = node
                    while parent[cur] is not None and parent[cur] != nxt:
                        cur = parent[cur]
                        path.append(cur)
                    path.append(nxt)
                    path.reverse()
                    return path
                if color[nxt] == 0:
                    parent[nxt] = node
                    found = walk(nxt)
                    if found:
                        return found
            color[node] = 2
            return []

        for node in list(self._nodes):
            if color[node] == 0:
                found = walk(node)
                if found:
                    return found
        return []

    def layers(self) -> list[list[str]]:
        """Each layer is a set of tasks whose dependencies are all in earlier layers."""
        if self._has_cycle():
            raise CycleError(self._cycle_path())
        remaining = {n: set(self._preds[n]) for n in self._nodes}
        layers: list[list[str]] = []
        placed = 0
        while placed < len(self._nodes):
            ready = sorted(n for n, preds in remaining.items() if not preds)
            if not ready:
                raise CycleError(self._cycle_path())
            layers.append(ready)
            for node in ready:
                del remaining[node]
                placed += 1
            for preds in remaining.values():
                preds.difference_update(ready)
        return layers


def main() -> None:
    dag = TaskDag()
    for name in ("fetch", "parse", "index", "report"):
        dag.add_task(name)
    dag.add_dependency("fetch", "parse")
    dag.add_dependency("parse", "index")
    dag.add_dependency("parse", "report")
    got = dag.layers()
    if got != [["fetch"], ["parse"], ["index", "report"]]:
        raise SystemExit(f"layers {got}")
    try:
        dag.add_dependency("index", "fetch")
        raise SystemExit("cycle was accepted")
    except CycleError as exc:
        if "fetch" not in exc.nodes or "index" not in exc.nodes:
            raise
    # The rejected edge must not stay in the graph.
    if dag.layers() != [["fetch"], ["parse"], ["index", "report"]]:
        raise SystemExit("rejected edge mutated the graph")
    print("layers=3 parallel=index,report cycle=rejected")
    print("APEX-077_OK")
    print("PASS")


if __name__ == "__main__":
    main()
