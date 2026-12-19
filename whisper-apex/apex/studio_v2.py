"""Whisper APEX v2.0 Studio — Unified v2.0 Assembly Facade."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, List

APEX_DIR = Path(__file__).resolve().parent
V2_PILLARS = ("personas_v2", "mcp_client", "atlas_v3", "multimodal")


class ApexStudioV2:
    """Unified entry point for Whisper APEX v2.0 Studio."""

    version = "2.0.0"

    def __init__(self) -> None:
        self.pillars = self.discover_pillars()

    def discover_pillars(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for pillar in V2_PILLARS:
            pdir = APEX_DIR / pillar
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
            raise ValueError(f"Unknown APEX v2 pillar: {pillar}")
        return importlib.import_module(f"apex.{pillar}.{module_name}")

    def status(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "pillar_counts": {k: len(v) for k, v in self.pillars.items()},
            "total_v2_modules": sum(len(v) for v in self.pillars.values()),
        }


if __name__ == "__main__":
    import json
    print(json.dumps(ApexStudioV2().status(), indent=2))
