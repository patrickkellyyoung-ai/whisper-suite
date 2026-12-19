import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_bench_advise import advise_benchmarks


def test_ai_bench_advise():
    tips = advise_benchmarks(
        {
            "allocations_per_call": 25.0,
            "vm_time_ms": 100.0,
            "native_time_ms": 5.0,
            "cache_hit_rate": 0.2,
        }
    )
    assert len(tips) == 3
    assert any("@cache" in t for t in tips)


if __name__ == "__main__":
    test_ai_bench_advise()
    print("WHISP-389_PASS")
