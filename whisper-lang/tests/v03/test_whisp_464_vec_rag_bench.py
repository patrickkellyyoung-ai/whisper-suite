import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.vec_rag_bench import run_vec_rag_benchmark


def test_vec_rag_benchmark():
    res = run_vec_rag_benchmark()
    assert res["queries"] == 4.0
    assert res["top1_accuracy"] == 1.0
    assert res["elapsed_s"] >= 0.0


if __name__ == "__main__":
    test_vec_rag_benchmark()
    print("WHISP-464_PASS")
