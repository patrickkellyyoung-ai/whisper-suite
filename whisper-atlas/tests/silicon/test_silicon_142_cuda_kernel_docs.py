"""Verify the kernel reference's listed paths, block sizes, and constraints."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_documented_sources_and_tests_exist():
    doc = ROOT / "docs" / "CUDA_KERNELS.md"
    text = doc.read_text(encoding="utf-8")
    for relative in re.findall(r"`(atlas/[A-Za-z0-9_./-]+\.py|tests/[A-Za-z0-9_./*-]+\.py)`", text):
        path = ROOT / relative
        if "*" in relative:
            assert list(path.parent.glob(path.name)), relative
        else:
            assert path.is_file(), relative


def test_packed_block_facts_match_source_constants():
    text = (ROOT / "docs" / "CUDA_KERNELS.md").read_text(encoding="utf-8")
    checks = {
        "q4_0_cu.py": ("Q4_0_BLOCK_SIZE = 32", "Q4_0_BYTES_PER_BLOCK = 18"),
        "q8_0_cu.py": ("Q8_0_BLOCK_SIZE = 32", "Q8_0_BYTES_PER_BLOCK = 34"),
        "iq4_xs_cu.py": ("IQ4_XS_BLOCK_BYTES = 136",),
        "cuda_q4_k.py": ("BLOCK_BYTES = 144",),
    }
    for filename, symbols in checks.items():
        source = next((ROOT / "atlas").rglob(filename)).read_text(encoding="utf-8")
        assert filename in text
        for symbol in symbols:
            assert symbol in source
    assert "does not establish GPU execution" in text
    assert "skip is not a passing GPU numerical result" in text


def main():
    test_documented_sources_and_tests_exist()
    test_packed_block_facts_match_source_constants()
    print("SILICON-142 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
