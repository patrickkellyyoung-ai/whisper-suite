"""Architecture guide checks tie its API references to actual source files."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_documented_runtime_apis_exist_and_links_resolve():
    guide_path = ROOT / "docs" / "PURE_SILICON.md"
    text = guide_path.read_text(encoding="utf-8")
    assert "get_driver()" in text and "compile_to_ptx" in text and "get_function" in text
    assert "CpuFallbackDispatcher" in text and "ExecutionBackend" in text
    for relative in re.findall(r"\]\((\.\./[^)]+)\)", text):
        assert (guide_path.parent / relative).resolve().is_file(), relative
    driver = (ROOT / "atlas" / "silicon" / "nvrtc_driver.py").read_text(encoding="utf-8")
    assert "def get_driver()" in driver and "def compile_to_ptx(" in driver and "def launch(" in driver
    fallback = (ROOT / "atlas" / "silicon" / "cpu_fallback.py").read_text(encoding="utf-8")
    assert "class CpuFallbackDispatcher" in fallback and "get_driver()" in fallback


def test_guide_qualifies_support_and_math_claims():
    text = (ROOT / "docs" / "PURE_SILICON.md").read_text(encoding="utf-8")
    assert "not proof" in text
    assert "does not guarantee inference" in text
    assert "reports no speedup" in text
    assert "COMPATIBILITY.md" in text and "KNOWN_LIMITATIONS.md" in text


def main():
    test_documented_runtime_apis_exist_and_links_resolve()
    test_guide_qualifies_support_and_math_claims()
    print("SILICON-141 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
