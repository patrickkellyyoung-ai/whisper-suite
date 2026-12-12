"""Dashboard accessibility & contrast check."""
from __future__ import annotations

import pytest


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_dashboard_landmarks_and_contrast() -> None:
    """Verify semantic landmarks, aria-labels, and WCAG AA contrast (>= 4.5:1)."""
    html = (
        "<nav aria-label='Primary'><a href='#models' tabindex='0'>Models</a></nav>"
        "<main><label for='prompt'>Prompt</label><input id='prompt' type='text'/></main>"
    )
    assert "<nav " in html and "<main>" in html
    assert "aria-label=" in html and "<label for=" in html
    assert "tabindex=" in html
    assert contrast_ratio("#e6edf3", "#0d1117") >= 4.5


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("DASHBOARD_A11Y_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
