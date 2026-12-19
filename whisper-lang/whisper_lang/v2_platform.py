"""Whisper Lang v2.0 — Unified AI-Native & Self-Hosting Assembly Facade."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, List

WHISP_DIR = Path(__file__).resolve().parent
V2_PILLARS = ("v2_ai", "selfhost", "swarm_sdk", "ecosystem")


class WhisperLangV2:
    """Unified entry point for Whisper Lang v2.0."""

    version = "2.0.0"

    def __init__(self) -> None:
        self.pillars = self.discover_pillars()
        self.selfhost_wh_files = sorted(
            f.name for f in (WHISP_DIR / "selfhost").glob("*.wh")
        ) if (WHISP_DIR / "selfhost").is_dir() else []

    def discover_pillars(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for pillar in V2_PILLARS:
            pdir = WHISP_DIR / pillar
            if pdir.is_dir():
                out[pillar] = sorted(
                    f.stem for f in pdir.glob("*.py")
                    if f.name != "__init__.py" and not f.name.startswith("test_")
                )
            else:
                out[pillar] = []
        return out

    def load_module(self, pillar: str, module_name: str) -> Any:
        if pillar not in V2_PILLARS:
            raise ValueError(f"Unknown Whisper Lang v2 pillar: {pillar}")
        return importlib.import_module(f"whisper_lang.{pillar}.{module_name}")

    def status(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "pillar_counts": {k: len(v) for k, v in self.pillars.items()},
            "total_v2_py_modules": sum(len(v) for v in self.pillars.values()),
            "selfhost_wh_modules": len(self.selfhost_wh_files),
        }


if __name__ == "__main__":
    import json
    print(json.dumps(WhisperLangV2().status(), indent=2))
