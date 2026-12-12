"""ATLAS-398: Test Phase 2 ArchitectureRegistry resolves every architecture ID cleanly."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.phase2_registry import register_phase2_architectures

EXPECTED_IDS = (
    "llama",
    "qwen2",
    "qwen2moe",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "deepseek2",
    "gemma4",
    "mistral3",
    "gpt-oss",
    "mellum",
    "muse-glimmer",
)


def main() -> int:
    reg = register_phase2_architectures()
    for arch_id in EXPECTED_IDS:
        desc = reg.resolve(arch_id)
        assert desc.arch_id == arch_id
        assert desc.plugin_module.startswith("atlas.")
    assert len(reg.list_architectures()) == len(EXPECTED_IDS)

    print(f"ATLAS-398 PASS: Phase2ArchRegistry resolved all {len(EXPECTED_IDS)} architectures cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
