"""SILICON-117: Remove `bin/llama-server.exe` requirement & add `--backend silicon|auto` flag.

Validates the backend selector with silicon and auto modes.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from atlas.silicon.backend_selector import BackendSelector


def test_backend_selector_silicon():
    """Test explicit silicon backend selection."""
    selector = BackendSelector(backend="silicon", device=0)
    backend = selector.select()
    assert backend == "silicon"


def test_backend_selector_auto():
    """Test auto backend selection (should prefer silicon if CUDA available)."""
    selector = BackendSelector(backend="auto", device=0)
    backend = selector.select()
    # Should prefer silicon if CUDA available
    assert backend in ("silicon", "llama-server")


def test_backend_selector_invalid():
    """Test invalid backend raises error."""
    selector = BackendSelector(backend="invalid", device=0)
    with pytest.raises(ValueError):
        selector.select()


def test_backend_selector_get_selected():
    """Test get_selected returns None before select, then backend after."""
    selector = BackendSelector(backend="silicon", device=0)
    assert selector.get_selected() is None
    selector.select()
    assert selector.get_selected() == "silicon"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-117 PASS: Backend selector verified")
    raise SystemExit(rc)
