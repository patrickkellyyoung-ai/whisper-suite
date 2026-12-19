"""WHISP-701 acceptance: cookbook exists, is structured, and every block runs."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: E402

COOKBOOK = ROOT / "docs" / "COOKBOOK_V1.md"


def _blocks(text: str) -> list[str]:
    blocks, in_block, buf = [], False, []
    for line in text.splitlines():
        stripped = line.strip()
        if not in_block and stripped.startswith("```whisper"):
            in_block, buf = True, []
            continue
        if in_block and stripped.startswith("```"):
            blocks.append("\n".join(buf) + "\n")
            in_block = False
            continue
        if in_block:
            buf.append(line)
    return blocks


@pytest.fixture(scope="module")
def cookbook_text():
    assert COOKBOOK.is_file(), "docs/COOKBOOK_V1.md is missing"
    return COOKBOOK.read_text(encoding="utf-8")


def test_structure(cookbook_text):
    for heading in ("# The Whisper Cookbook", "## 2. Your first program",
                    "## 6. Making decisions", "## 8. Functions",
                    "## 10. Using Python libraries", "## 12. Troubleshooting"):
        assert heading in cookbook_text, heading
    assert len(cookbook_text) > 4000  # a real cookbook, not a stub page


def test_every_whisper_block_runs(cookbook_text):
    blocks = _blocks(cookbook_text)
    assert len(blocks) >= 10, f"expected a full beginner-to-pro set, found {len(blocks)}"
    for index, source in enumerate(blocks, start=1):
        _ret, _out, _globals = run_whisper_program(
            source, call_main=True, capture_stdout=True)


def test_spot_outputs(cookbook_text):
    blocks = _blocks(cookbook_text)

    def output_of(needle):
        for source in blocks:
            if needle in source:
                _ret, out, _g = run_whisper_program(
                    source, call_main=True, capture_stdout=True)
                return out
        raise AssertionError(f"no cookbook block contains {needle!r}")

    assert output_of('print("Hello, Cookbook!")') == ["Hello, Cookbook!"]
    assert output_of("fn add(a, b)") == ["42"]
    assert output_of("pyimport json") == ['{"a": 1}']
    assert output_of("for i in 0..5") == ["0", "1", "4", "9", "16"]


def test_no_placeholder_text(cookbook_text):
    lowered = cookbook_text.lower()
    assert "lorem" not in lowered
    assert "coming soon" not in lowered


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: cookbook structure complete; every whisper block executes")
        print("WHISP-701 PASS: beginner-to-pro cookbook for non-programmers")
    raise SystemExit(rc)
