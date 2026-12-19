"""NVRTC diagnostic parsing/formatting tests, independent of CUDA hardware."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.nvrtc_diag import SourceLocation, format_nvrtc_diagnostics, parse_source_location


def test_parses_common_nvrtc_locations():
    assert parse_source_location("C:/src/kernel.cu(12,7): error: invalid") == SourceLocation(12, 7)
    assert parse_source_location("kernel.cuh:4:2: error: bad") == SourceLocation(4, 2)
    assert parse_source_location("error: no source position") is None


def test_formats_context_and_marks_exact_line():
    source = "first\nsecond\nthird\nfourth\nfifth"
    log = "kernel.cu(3,2): error: invalid token"
    result = format_nvrtc_diagnostics(source, log, context=1, source_name="kernel.cu")
    assert log in result
    assert "  2 | second" in result
    assert "> 3 | third" in result
    assert "  4 | fourth" in result


def test_deduplicates_references_and_tolerates_external_lines():
    source = "alpha\nbeta"
    log = "kernel.cu(2): error: one\nkernel.cu(2,4): note: repeat\nkernel.cu(99): error: external"
    result = format_nvrtc_diagnostics(source, log, context=4)
    assert result.count("Source context at") == 1
    assert "kernel.cu(99): error: external" in result
    assert "> 2 | beta" in result


def test_rejects_bad_input_and_empty_log_is_explicit():
    assert "(no compiler diagnostics)" in format_nvrtc_diagnostics("x", "")
    for fn in (lambda: parse_source_location(None),
               lambda: format_nvrtc_diagnostics("x", "log", context=-1),
               lambda: format_nvrtc_diagnostics("x", "log", source_name=" ")):
        try:
            fn()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("invalid diagnostic input should fail clearly")


def main():
    test_parses_common_nvrtc_locations()
    test_formats_context_and_marks_exact_line()
    test_deduplicates_references_and_tolerates_external_lines()
    test_rejects_bad_input_and_empty_log_is_explicit()
    print("SILICON-015 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
