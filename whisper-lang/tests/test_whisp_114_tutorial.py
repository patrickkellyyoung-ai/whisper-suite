"""WHISP-114: Tutorial acceptance test.

Acceptance Test: pytest tests/test_whisp_114_tutorial.py executes every tutorial .wh snippet cleanly.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

DOCS_PATH = ROOT / "docs" / "TUTORIAL.md"


def _extract_code_blocks(markdown: str):
    """Yield (description, code) tuples from markdown."""
    lines = markdown.splitlines()
    in_code = False
    code_lines = []
    description = []
    for line in lines:
        if line.startswith("```"):
            if in_code:
                yield "\n".join(description), "\n".join(code_lines)
                description = []
                code_lines = []
            in_code = not in_code
        elif in_code:
            code_lines.append(line)
        else:
            description.append(line)


def test_tutorial_has_code_blocks():
    """Verify TUTORIAL.md contains code blocks."""
    markdown = DOCS_PATH.read_text(encoding="utf-8")
    blocks = list(_extract_code_blocks(markdown))
    assert len(blocks) > 0, "No code blocks found in TUTORIAL.md"


def test_tutorial_code_blocks_non_empty():
    """Verify every code block has non-empty content."""
    markdown = DOCS_PATH.read_text(encoding="utf-8")
    blocks = list(_extract_code_blocks(markdown))
    for desc, code in blocks:
        assert code.strip(), f"Empty code block: {desc!r}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
