"""Tests for APEX-113 (apex/memory/semantic_search.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.memory.semantic_search import SemanticIndex


def test_semantic_search_ranking() -> None:
    idx = SemanticIndex()
    idx.add("d1", "SQLite WAL database schema and migrations", {"topic": "db"})
    idx.add("d2", "CUDA PTX kernel for RMSNorm and Q8_0 matmul", {"topic": "gpu"})
    idx.add("d3", "React dark mode CSS theme and keyboard shortcuts", {"topic": "ui"})

    results = idx.search("database schema migrations", top_k=2)
    assert len(results) == 2
    assert results[0].id == "d1"
    assert results[0].score > results[1].score

    gpu_results = idx.search("CUDA kernel matmul", top_k=1)
    assert gpu_results[0].id == "d2"


if __name__ == "__main__":
    test_semantic_search_ranking()
    print("APEX-113 PASS: semantic_search.py ranked relevant documents first")