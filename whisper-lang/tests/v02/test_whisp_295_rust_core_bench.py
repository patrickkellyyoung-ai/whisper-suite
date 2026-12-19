import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.rust_core_bench import run_benchmark


def test_rust_core_benchmark():
    res = run_benchmark()
    assert res["cpython_loop_s"] > 0.0
    assert res["whisper_core_run_s"] > 0.0


if __name__ == "__main__":
    test_rust_core_benchmark()
    print("WHISP-295_PASS")
