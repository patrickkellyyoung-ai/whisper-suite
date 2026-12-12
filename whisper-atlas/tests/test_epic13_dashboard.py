"""Epic 13 full Dashboard integration & visual verification."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_dashboard_a11y import test_dashboard_landmarks_and_contrast
from tests.test_dashboard_api import (
    test_dashboard_ollama_and_openai_schemas,
    test_dashboard_telemetry_schema,
)
from tests.test_dashboard_browser import test_dashboard_dom_contains_golden_model


def test_epic13_end_to_end() -> None:
    """Verify dashboard API, SSE, browser DOM, and accessibility together."""
    test_dashboard_telemetry_schema()
    test_dashboard_ollama_and_openai_schemas()
    test_dashboard_dom_contains_golden_model()
    test_dashboard_landmarks_and_contrast()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("EPIC13_DASHBOARD_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
