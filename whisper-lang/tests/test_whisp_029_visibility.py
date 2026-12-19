"""WHISP-029: Test public/private visibility enforcement across module boundaries."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.visibility import VisibilityChecker, VisibilityError


def test_visibility_enforcement() -> None:
    vc = VisibilityChecker()
    vc.register("math", "add", is_public=True)
    vc.register("math", "_helper", is_public=False)

    # Same-module private access allowed
    assert vc.check_access("math", "math", "_helper").name == "_helper"
    # Cross-module public access allowed
    assert vc.check_access("app", "math", "add").is_public is True

    # Cross-module private access rejected
    try:
        vc.check_access("app", "math", "_helper")
        raise AssertionError("Expected VisibilityError for private cross-module access")
    except VisibilityError:
        pass


if __name__ == "__main__":
    test_visibility_enforcement()
    print("WHISP-029 PASS: VisibilityChecker enforced pub vs private across module boundaries.")
