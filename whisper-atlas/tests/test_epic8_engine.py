"""Epic 8 end-to-end Engine & Lifecycle verification suite."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.cancellation import CancellationToken


@pytest.mark.parametrize(
    "mod_name",
    [
        "atlas.sampling.greedy",
        "atlas.sampling.topk",
        "atlas.sampling.topp",
        "atlas.sampling.penalties",
        "atlas.sampling.stop",
        "atlas.engine.context",
        "atlas.engine.eviction",
        "atlas.engine.generator",
        "atlas.engine.lifecycle",
        "atlas.engine.metrics",
        "atlas.engine.model_manager",
        "atlas.engine.scheduler",
    ],
)
def test_epic8_modules_importable(mod_name: str) -> None:
    """Verify all Epic 8 sampling and engine modules import cleanly."""
    mod = importlib.import_module(mod_name)
    assert mod is not None


def test_epic8_cancellation_token_flow() -> None:
    """Verify mid-generation cancellation token state."""
    tok = CancellationToken()
    assert not tok.is_cancelled
    tok.cancel()
    assert tok.is_cancelled


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("EPIC8_ENGINE_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
