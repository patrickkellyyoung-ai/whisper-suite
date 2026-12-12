"""ATLAS-398: Register all Phase 2 architectures in ArchitectureRegistry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ArchDescriptor:
    arch_id: str
    family: str
    is_moe: bool
    plugin_module: str


PHASE2_ARCHITECTURES: tuple[ArchDescriptor, ...] = (
    ArchDescriptor("llama", "llama", False, "atlas.arch.llama_gguf"),
    ArchDescriptor("qwen2", "qwen", False, "atlas.arch.qwen2"),
    ArchDescriptor("qwen2moe", "qwen", True, "atlas.moe.qwen_fine_moe"),
    ArchDescriptor("qwen35", "qwen", False, "atlas.arch.qwen2"),
    ArchDescriptor("qwen35moe", "qwen", True, "atlas.moe.qwen_fine_moe"),
    ArchDescriptor("qwen4exp", "qwen", True, "atlas.moe.qwen_fine_moe"),
    ArchDescriptor("deepseek2", "deepseek", True, "atlas.arch.deepseek2"),
    ArchDescriptor("gemma4", "gemma", False, "atlas.arch.llama_gguf"),
    ArchDescriptor("mistral3", "mistral", False, "atlas.arch.mistral3"),
    ArchDescriptor("gpt-oss", "gpt_oss", True, "atlas.moe.gpt_oss_moe"),
    ArchDescriptor("mellum", "mellum", False, "atlas.arch.llama_gguf"),
    ArchDescriptor("muse-glimmer", "muse", False, "atlas.arch.muse_glimmer"),
)


class Phase2ArchRegistry:
    def __init__(self) -> None:
        self._by_id: Dict[str, ArchDescriptor] = {}
        for desc in PHASE2_ARCHITECTURES:
            self._by_id[desc.arch_id] = desc

    def resolve(self, arch_id: str) -> ArchDescriptor:
        key = arch_id.strip().lower()
        if key not in self._by_id:
            raise KeyError(f"Unknown Phase 2 architecture: {arch_id}")
        return self._by_id[key]

    def list_architectures(self) -> List[str]:
        return list(self._by_id.keys())


def register_phase2_architectures() -> Phase2ArchRegistry:
    return Phase2ArchRegistry()
