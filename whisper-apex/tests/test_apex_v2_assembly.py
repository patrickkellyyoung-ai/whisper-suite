"""End-to-end integration verification for Whisper APEX v2.0 Studio assembly."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.studio_v2 import ApexStudioV2


def test_apex_v2_pillars_discovered():
    studio = ApexStudioV2()
    st = studio.status()
    assert st["version"] == "2.0.0"
    assert st["total_v2_modules"] >= 100
    for pillar in ("personas_v2", "mcp_client", "atlas_v3", "multimodal"):
        assert st["pillar_counts"][pillar] >= 15, f"Pillar {pillar} underpopulated: {st['pillar_counts']}"


def test_apex_v2_core_modules_importable():
    studio = ApexStudioV2()
    core_checks = [
        ("personas_v2", "cast_room"),
        ("personas_v2", "crosstalk_loop"),
        ("personas_v2", "event_bus"),
        ("mcp_client", "circuit_breaker"),
        ("mcp_client", "approval_gate"),
        ("atlas_v3", "backend_switcher"),
        ("atlas_v3", "gguf_inspector"),
        ("multimodal", "doc_extractor"),
        ("multimodal", "cli_v2"),
    ]
    for pillar, mod_name in core_checks:
        mod = studio.load_module(pillar, mod_name)
        assert mod is not None
