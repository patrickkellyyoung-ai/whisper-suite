"""WHISP-679: Security Model & Sandbox Documentation acceptance test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

DOCS_PATH = ROOT / "docs" / "SECURITY.md"


def test_security_doc_exists():
    """Verify SECURITY.md exists and has content."""
    assert DOCS_PATH.exists()
    content = DOCS_PATH.read_text(encoding="utf-8")
    assert len(content) > 0


def test_security_doc_has_sandbox_section():
    """Verify the doc covers the sandbox model."""
    content = DOCS_PATH.read_text(encoding="utf-8")
    assert "Sandbox" in content
    assert "Permission" in content


def test_security_doc_has_network_section():
    """Verify the doc covers network security."""
    content = DOCS_PATH.read_text(encoding="utf-8")
    assert "Network" in content
    assert "TLS" in content


def test_security_doc_has_filesystem_section():
    """Verify the doc covers filesystem security."""
    content = DOCS_PATH.read_text(encoding="utf-8")
    assert "Filesystem" in content or "File" in content


def test_security_doc_has_best_practices():
    """Verify the doc includes best practices."""
    content = DOCS_PATH.read_text(encoding="utf-8")
    assert "Best Practices" in content


def test_security_doc_has_vulnerability_reporting():
    """Verify the doc includes vulnerability reporting info."""
    content = DOCS_PATH.read_text(encoding="utf-8")
    assert "Reporting Vulnerabilities" in content or "vulnerabilit" in content.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
