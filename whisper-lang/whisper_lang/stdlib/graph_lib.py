"""Directed graphs: cycles, topological sort, BFS/DFS, and Dijkstra (WHISP-325)."""
from __future__ import annotations

import sys

# Running this file directly puts stdlib/ on sys.path, which shadows the
# stdlib `collections` module with whisper_lang/stdlib/collections.py.
if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

import heapq
from collections import defaultdict, deque
from typing import Hashable, Optional, Sequence

Node = Hashable


class GraphError(ValueError):
    pass


class Digraph:
    def __init__(self) -> None:
        self._out: dict[Node, list[tuple[Node, float]]] = defaultdict(list)
        self._nodes: set[Node] = set()

    def add_node(self, node: Node) -> None:
        if node is None or (isinstance(node, str) and not node.strip()):
            raise GraphError("node name is empty")
        self._nodes.add(node)

    def add_edge(self, src: Node, dst: Node, weight: float = 1.0) -> None:
        if weight < 0:
            raise GraphError("Dijkstra weights must be >= 0")
        self.add_node(src)
        self.add_node(dst)
        self._out[src].append((dst, float(weight)))

    def neighbors(self, node: Node) -> list[Node]:
        if node not in self._nodes:
            raise GraphError(f"unknown node {node!r}")
        return [dst for dst, _weight in self._out[node]]

    def has_cycle(self) -> bool:
        color = {node: 0 for node in self._nodes}

        def visit(node: Node) -> bool:
            color[node] = 1
            for dst in self.neighbors(node):
                if color[dst] == 1:
                    return True
                if color[dst] == 0 and visit(dst):
                    return True
            color[node] = 2
            return False

        return any(color[node] == 0 and visit(node) for node in list(self._nodes))

    def topological_sort(self) -> list[Node]:
        indegree = {node: 0 for node in self._nodes}
        for src in self._nodes:
            for dst in self.neighbors(src):
                indegree[dst] += 1
        ready = sorted((node for node, degree in indegree.items() if degree == 0), key=repr)
        order: list[Node] = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for dst in self.neighbors(node):
                indegree[dst] -= 1
                if indegree[dst] == 0:
                    ready.append(dst)
                    ready.sort(key=repr)
        if len(order) != len(self._nodes):
            raise GraphError("graph has a cycle")
        return order

    def bfs(self, start: Node) -> list[Node]:
        if start not in self._nodes:
            raise GraphError(f"unknown node {start!r}")
        seen = {start}
        order = []
        queue: deque[Node] = deque([start])
        while queue:
            node = queue.popleft()
            order.append(node)
            for dst in self.neighbors(node):
                if dst not in seen:
                    seen.add(dst)
                    queue.append(dst)
        return order

    def dfs(self, start: Node) -> list[Node]:
        if start not in self._nodes:
            raise GraphError(f"unknown node {start!r}")
        seen = set()
        order = []

        def visit(node: Node) -> None:
            seen.add(node)
            order.append(node)
            for dst in self.neighbors(node):
                if dst not in seen:
                    visit(dst)

        visit(start)
        return order

    def dijkstra(self, start: Node, goal: Node) -> tuple[list[Node], float]:
        if start not in self._nodes or goal not in self._nodes:
            raise GraphError("start and goal must be nodes")
        best = {start: 0.0}
        prev: dict[Node, Node] = {}
        heap = [(0.0, 0, start)]
        tie = 1
        while heap:
            dist, _seq, node = heapq.heappop(heap)
            if dist != best.get(node):
                continue
            if node == goal:
                break
            for dst, weight in self._out[node]:
                nxt = dist + weight
                if nxt < best.get(dst, float("inf")):
                    best[dst] = nxt
                    prev[dst] = node
                    heapq.heappush(heap, (nxt, tie, dst))
                    tie += 1
        if goal not in best:
            raise GraphError(f"no path from {start!r} to {goal!r}")
        path = [goal]
        while path[-1] != start:
            path.append(prev[path[-1]])
        path.reverse()
        return path, best[goal]


def _self_test() -> None:
    graph = Digraph()
    graph.add_edge("a", "b", 1)
    graph.add_edge("a", "c", 4)
    graph.add_edge("b", "c", 1)
    graph.add_edge("c", "d", 1)
    assert graph.has_cycle() is False
    order = graph.topological_sort()
    assert order.index("a") < order.index("b") < order.index("d")
    assert order.index("a") < order.index("c")
    path, cost = graph.dijkstra("a", "d")
    assert path == ["a", "b", "c", "d"]
    assert cost == 3
    assert graph.bfs("a")[0] == "a"
    assert graph.dfs("a")[0] == "a"
    cyclic = Digraph()
    cyclic.add_edge("x", "y")
    cyclic.add_edge("y", "x")
    assert cyclic.has_cycle() is True
    try:
        cyclic.topological_sort()
        raise AssertionError("a cycle must fail topo sort")
    except GraphError:
        pass
    try:
        graph.add_edge("a", "b", -1)
        raise AssertionError("a negative weight must fail")
    except GraphError:
        pass
    print("WHISP_325_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("graph_lib.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
