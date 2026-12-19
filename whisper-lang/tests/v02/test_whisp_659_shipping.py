"""WHISP-659: Shipping & Deployment Guide.

Verifies docs/SHIPPING.md exists and contains required sections.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHIPPING = ROOT / "docs" / "SHIPPING.md"


def test_shipping_guide_exists():
    assert SHIPPING.exists(), f"Missing {SHIPPING}"


def test_shipping_guide_sections():
    text = SHIPPING.read_text(encoding="utf-8")
    required = [
        "## Overview",
        "## Prerequisites",
        "## Building Native Executables",
        "## WebAssembly Deployment",
        "## Cross-Compilation",
        "## Packaging & Distribution",
        "## CI/CD Integration",
        "## Troubleshooting",
    ]
    for section in required:
        assert section in text, f"Missing section: {section}"


def test_shipping_guide_content():
    text = SHIPPING.read_text(encoding="utf-8")
    # Check for key commands and targets
    assert "whisper build" in text
    assert "whisper package" in text
    assert "x86_64-unknown-linux-gnu" in text
    assert "wasm32-unknown-unknown" in text
    assert "GitHub Actions" in text


if __name__ == "__main__":
    test_shipping_guide_exists()
    test_shipping_guide_sections()
    test_shipping_guide_content()
    print("WHISP-659 PASS: Shipping & Deployment Guide verified")
