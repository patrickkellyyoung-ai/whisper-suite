import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.coverage import Coverage


def test_partial_run_reports_the_missed_line():
    cov = Coverage()
    lines = ["def branch(flag):", "    if flag:", "        return 1", "    return 0"]
    cov.watch("sample.wh", lines)
    for line in (1, 2, 3):
        cov.mark("sample.wh", line)
    assert cov.missing("sample.wh") == [4]
    assert cov.percent("sample.wh") == 75.0
    text = cov.text_report()
    assert "sample.wh  75%  4" in text
    page = cov.html_report()
    assert "missing: 4" in page
    assert "<html>" in page


def test_full_run_has_no_missing_lines():
    cov = Coverage()
    cov.watch("full.wh", ["a = 1", "b = 2"])
    cov.mark("full.wh", 1)
    cov.mark("full.wh", 2)
    assert cov.missing("full.wh") == []
    assert cov.percent() == 100.0


def test_trace_records_executed_python_lines():
    here = Path(__file__).resolve()
    cov = Coverage()

    def branch(flag):
        if flag:
            return 1
        return 0

    cov.trace(str(here), lambda: branch(False))
    recorded = next(iter(cov.executed.values()))
    assert recorded
    assert branch(True) == 1
