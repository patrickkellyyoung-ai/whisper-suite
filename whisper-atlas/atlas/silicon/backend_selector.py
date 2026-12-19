"""SILICON-117: Pure-Silicon backend selector (no llama-server).

Routes inference through the Pure-Silicon NVRTC CUDA engine with
automatic backend detection. The legacy llama-server backend has been
removed entirely — this package is 0% llama.cpp. ``--backend`` accepts
``silicon`` (force the NVRTC CUDA engine) or ``auto`` (prefer silicon,
raise if CUDA is unavailable).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

from atlas.silicon.nvrtc_driver import get_driver


@dataclass(frozen=True)
class BackendConfig:
    """Backend configuration."""
    backend: str  # "silicon" | "auto"
    device: int = 0
    vram_limit_mb: Optional[int] = None


class BackendSelector:
    """Selects and validates the Pure-Silicon inference backend.

    Supports:
      - "silicon": Force Pure-Silicon NVRTC CUDA engine
      - "auto": Auto-detect (silicon preferred; raise if CUDA unavailable)
    """

    def __init__(self, backend: str = "auto", device: int = 0):
        self.backend = backend
        self.device = device
        self._selected: Optional[str] = None

    def select(self) -> str:
        """Select and return the active backend name."""
        if self._selected is not None:
            return self._selected

        if self.backend == "silicon":
            self._selected = "silicon"
            self._verify_silicon()
            return self._selected

        if self.backend == "auto":
            # Pure-Silicon is the only backend; verify CUDA is available.
            self._verify_silicon()
            self._selected = "silicon"
            return self._selected

        raise ValueError(f"Unknown backend: {self.backend!r}. Use 'silicon' or 'auto'.")

    def _verify_silicon(self) -> None:
        """Verify Silicon CUDA engine is available."""
        try:
            driver = get_driver()
            if driver is None:
                raise RuntimeError("Silicon driver not available")
        except Exception as exc:
            raise RuntimeError(f"Silicon backend unavailable: {exc}") from exc

    def get_selected(self) -> Optional[str]:
        """Get the selected backend without selecting if not yet done."""
        return self._selected


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Whisper ATLAS Pure-Silicon Backend Selector")
    parser.add_argument(
        "--backend",
        choices=["silicon", "auto"],
        default="auto",
        help="Inference backend: silicon (Pure-Silicon CUDA) or auto (detect)",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index (default: 0)",
    )
    return parser.parse_args()


def main() -> int:
    """Self-test the backend selector."""
    # Test silicon selection
    selector = BackendSelector(backend="silicon", device=0)
    backend = selector.select()
    assert backend == "silicon", f"Expected silicon, got {backend}"
    print("SILICON-117 PASS: Backend selector verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
