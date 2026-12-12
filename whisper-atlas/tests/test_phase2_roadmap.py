"""ATLAS-297: Verify docs/PHASE_2_ROADMAP.md maps cleanly to existing ABCs and modules."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROADMAP = ROOT / "docs" / "PHASE_2_ROADMAP.md"

REQUIRED_SECTIONS = ("MoE", "Paged KV", "LoRA", "Vulkan", "Multimodal")
REFERENCED_PATHS = (
    "atlas/arch/registry.py",
    "atlas/arch/compat.py",
    "atlas/registry.py",
    "atlas/interfaces.py",
    "atlas/backends/registry.py",
    "atlas/api/routes_openai.py",
    "atlas_core/src/kv_cache.rs",
    "atlas_core/src/cuda/kv_cache.rs",
    "atlas_core/src/model/block.rs",
    "atlas_core/src/cuda/ffi.rs",
)


def main() -> int:
    assert ROADMAP.exists(), f"Missing {ROADMAP}"
    text = ROADMAP.read_text(encoding="utf-8")
    for sec in REQUIRED_SECTIONS:
        assert sec in text, f"Missing roadmap section: {sec}"
    for rel in REFERENCED_PATHS:
        assert rel in text, f"Roadmap missing reference to {rel}"
        assert (ROOT / rel).exists(), f"Referenced extension point does not exist: {rel}"

    print(f"ATLAS-297 PASS: {ROADMAP.name} maps cleanly to {len(REFERENCED_PATHS)} existing extension points.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
