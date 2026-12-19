"""WHISP-269: Tests for native `.exe` vs Python speed benchmark suite (5 kernels)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.native_kernels_bench import run_benchmarks


def test_five_kernels_benchmark() -> None:
    results = run_benchmarks(with_native=True)
    assert len(results) == 5
    names = [r.name for r in results]
    assert names == ["prime_sieve", "matmul", "json_parse", "word_count", "sort"]
    for r in results:
        assert r.python_ms >= 0.0


def main() -> int:
    test_five_kernels_benchmark()
    print("WHISP-269 PASS: 5-kernel native .exe vs Python benchmark suite verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
