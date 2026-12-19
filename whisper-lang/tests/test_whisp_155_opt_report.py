import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.whisp_opt_report import generate_report


def test_opt_report():
    report = generate_report(iterations=50)
    assert "top_bottlenecks" in report
    assert len(report["top_bottlenecks"]) > 0
    top = report["top_bottlenecks"][0]
    assert "function" in top
    assert "cumulative_time_s" in top
    assert top["calls"] >= 1


if __name__ == "__main__":
    test_opt_report()
    print("WHISP-155_PASS")
