"""End-to-end integration verification for Whisper Lang v2.0 assembly."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.v2_platform import WhisperLangV2


def test_whisper_lang_v2_pillars_discovered():
    wl = WhisperLangV2()
    st = wl.status()
    assert st["version"] == "2.0.0"
    assert st["total_v2_py_modules"] >= 90
    assert st["selfhost_wh_modules"] >= 15
    for pillar in ("v2_ai", "selfhost", "swarm_sdk", "ecosystem"):
        assert st["pillar_counts"][pillar] >= 8, f"Pillar {pillar} underpopulated: {st['pillar_counts']}"


def test_whisper_lang_v2_core_modules_importable():
    wl = WhisperLangV2()
    core_checks = [
        ("v2_ai", "agent_syntax"),
        ("v2_ai", "cpu_tensor_rt"),
        ("selfhost", "bootstrap_stage1"),
        ("selfhost", "bootstrap_stage2"),
        ("swarm_sdk", "agora_wh_runner"),
        ("ecosystem", "dap_debugger"),
    ]
    for pillar, mod_name in core_checks:
        mod = wl.load_module(pillar, mod_name)
        assert mod is not None
