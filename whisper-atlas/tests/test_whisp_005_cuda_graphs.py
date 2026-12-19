"""WHISP-005: CUDA Graphs acceptance test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from atlas.silicon.cuda_graphs import CudaGraphs  # noqa: E402


def test_cuda_graphs_basic():
    """Test basic CUDA Graphs capture & replay."""
    graphs = CudaGraphs()

    def test_func(x: int, y: int) -> int:
        return x + y

    result = graphs.capture("add", test_func, 3, 4)
    assert result["graph_id"] is not None
    assert result["status"] == "captured"
    assert result["result"] == 7

    replayed = graphs.replay(result["graph_id"])
    assert replayed == 7


def test_cuda_graphs_multiple():
    """Test capturing multiple graphs."""
    graphs = CudaGraphs()

    def add(a: int, b: int) -> int:
        return a + b

    def sub(a: int, b: int) -> int:
        return a - b

    r1 = graphs.capture("add1", add, 10, 20)
    r2 = graphs.capture("sub1", sub, 20, 10)

    assert len(graphs.list_graphs()) == 2
    assert graphs.replay(r1["graph_id"]) == 30
    assert graphs.replay(r2["graph_id"]) == 10


def test_cuda_graphs_clear():
    """Test clearing graphs."""
    graphs = CudaGraphs()

    def add(a: int, b: int) -> int:
        return a + b

    graphs.capture("add1", add, 1, 2)
    assert len(graphs.list_graphs()) == 1

    graphs.clear()
    assert len(graphs.list_graphs()) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
