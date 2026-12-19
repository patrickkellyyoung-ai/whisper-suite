"""End-to-end integration verification for Whisper ATLAS v3.0 Zero-Wrapper assembly."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native import AtlasV3Engine, detect_native_hardware


def test_atlas_v3_pillars_discovered():
    engine = AtlasV3Engine()
    st = engine.status()
    assert st["version"] == "3.0.0"
    assert st["zero_wrapper"] is True
    assert st["total_native_modules"] >= 150
    for pillar in ("gguf", "runtime", "text", "perf", "cutover"):
        assert st["pillar_counts"][pillar] >= 15, f"Pillar {pillar} underpopulated: {st['pillar_counts']}"


def test_atlas_v3_live_hardware_probe():
    hw = detect_native_hardware()
    assert hw["backend"] in ("cuda_nvrtc", "vulkan", "cpu")
    assert hw["cuda_driver"] is True
    assert hw["cuda_device_count"] >= 1
    assert hw["nvrtc_available"] is True


def test_atlas_v3_core_modules_importable():
    engine = AtlasV3Engine()
    core_checks = [
        ("gguf", "mmap_header"),
        ("gguf", "fp16_bf16_loader"),
        ("gguf", "cpu_quant_matvec"),
        ("runtime", "activation_arena"),
        ("runtime", "dense_layer"),
        ("text", "bpe_tokenizer"),
        ("text", "chat_template"),
        ("perf", "cont_batch_queue"),
        ("cutover", "atlas_doctor"),
        ("cutover", "atlas_v3_cli"),
    ]
    for pillar, mod_name in core_checks:
        mod = engine.load_module(pillar, mod_name)
        assert mod is not None
