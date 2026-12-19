"""WHISP-325: topological sort, cycle detection, and Dijkstra."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.graph_lib import Digraph, GraphError


def _sample() -> Digraph:
    graph = Digraph()
    graph.add_edge("fetch", "parse", 2)
    graph.add_edge("parse", "plan", 3)
    graph.add_edge("fetch", "plan", 9)
    graph.add_edge("plan", "emit", 1)
    graph.add_node("orphan")
    return graph


def test_topological_sort_respects_edges_and_cycles_fail():
    graph = _sample()
    assert graph.has_cycle() is False
    order = graph.topological_sort()
    assert order.index("fetch") < order.index("parse") < order.index("plan") < order.index("emit")
    assert "orphan" in order
    loop = Digraph()
    loop.add_edge("a", "b")
    loop.add_edge("b", "c")
    loop.add_edge("c", "a")
    assert loop.has_cycle() is True
    try:
        loop.topological_sort()
        raise AssertionError("a cycle must refuse topological sort")
    except GraphError as exc:
        assert "cycle" in str(exc)


def test_dijkstra_picks_the_cheaper_path():
    graph = _sample()
    path, cost = graph.dijkstra("fetch", "emit")
    assert path == ["fetch", "parse", "plan", "emit"]
    assert cost == 6
    direct = Digraph()
    direct.add_edge("a", "b", 5)
    direct.add_edge("a", "c", 1)
    direct.add_edge("c", "b", 1)
    path, cost = direct.dijkstra("a", "b")
    assert path == ["a", "c", "b"]
    assert cost == 2
    try:
        direct.dijkstra("b", "a")
        raise AssertionError("a missing path must fail")
    except GraphError as exc:
        assert "no path" in str(exc)


def test_bfs_dfs_and_bad_weights():
    graph = Digraph()
    graph.add_edge("a", "b")
    graph.add_edge("a", "c")
    graph.add_edge("b", "d")
    assert graph.bfs("a") == ["a", "b", "c", "d"]
    assert graph.dfs("a") == ["a", "b", "d", "c"]
    try:
        graph.add_edge("a", "z", -2)
        raise AssertionError("a negative weight must fail")
    except GraphError as exc:
        assert "weight" in str(exc)
    try:
        graph.bfs("missing")
        raise AssertionError("an unknown start must fail")
    except GraphError as exc:
        assert "unknown" in str(exc)
