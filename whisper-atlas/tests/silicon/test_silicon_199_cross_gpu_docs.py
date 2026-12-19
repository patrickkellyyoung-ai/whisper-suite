"""Ensure cross-GPU documentation maps to real interfaces and limits claims."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_documented_cross_gpu_apis_and_evidence_links_exist():
    path = ROOT / "docs" / "CROSS_GPU_PURE_SILICON.md"
    text = path.read_text(encoding="utf-8")
    driver = (ROOT / "atlas" / "silicon" / "wgpu_driver.py").read_text(encoding="utf-8")
    assert "def get_wgpu_driver(" in driver and "def list_adapters(" in driver
    assert "def dispatch(" in driver and "def compile_compute(" in driver
    assert "get_wgpu_driver()" in text and "WgpuComputeDriver" in text
    assert "2 of 108" in text
    for link in re.findall(r"\]\((\.\./[^)]+)\)", text):
        assert (path.parent / link).resolve().is_file(), link
    for filename in ("test_day0_wgpu_cross_gpu.py", "test_silicon_151_adapters.py"):
        assert (ROOT / "tests" / "silicon" / filename).is_file()


def test_vendor_rows_remain_qualified_and_separate_from_inference():
    text = (ROOT / "docs" / "CROSS_GPU_PURE_SILICON.md").read_text(encoding="utf-8")
    assert "Unverified unless a test run" in text
    assert "not a passing model-inference test" in text
    assert "HIP/ROCm and native Metal are not implied" in text


def main():
    test_documented_cross_gpu_apis_and_evidence_links_exist()
    test_vendor_rows_remain_qualified_and_separate_from_inference()
    print("SILICON-199 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
