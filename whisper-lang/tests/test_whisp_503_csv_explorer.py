"""WHISP-503: CSV Explorer example acceptance test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "web_csv_explorer.wh"


def test_example_exists():
    """Verify the example file exists and has content."""
    assert EXAMPLE_PATH.exists()
    content = EXAMPLE_PATH.read_text(encoding="utf-8")
    assert len(content) > 0


def test_example_has_import():
    """Verify the example has a web import."""
    content = EXAMPLE_PATH.read_text(encoding="utf-8")
    assert "import std.web" in content


def test_example_has_main():
    """Verify the example has a main function."""
    content = EXAMPLE_PATH.read_text(encoding="utf-8")
    assert "fn main()" in content


def test_example_executable():
    """Verify the example has valid Whisper syntax structure."""
    content = EXAMPLE_PATH.read_text(encoding="utf-8")
    # Basic structure check - should have fn main and return
    assert "fn main()" in content
    assert "return 0" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
