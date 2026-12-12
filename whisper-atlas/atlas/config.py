from dataclasses import dataclass, field
from typing import List, Any

@dataclass
class AtlasConfig:
    model_roots: List[str] = field(default_factory=list)
    ports: List[int] = field(default_factory=list)
    thread_counts: int = 1
    gpu_limits: int = 0
    default_sampling: Any = None

    def validate(self):
        if any(port < 0 for port in self.ports):
            raise ValueError('Invalid ports: must be non-negative')
        if self.thread_counts < 0:
            raise ValueError('Invalid thread count: must be non-negative')
        if self.gpu_limits < 0:
            raise ValueError('Invalid GPU limit: must be non-negative')
        if not self.model_roots:
            raise ValueError('Model roots cannot be empty')


# --- ATLAS-224: Swap/VRAM safety ceiling config ---
from dataclasses import dataclass as _dc


@_dc
class VramSafetyConfig:
    """Hard cap max_vram_fraction (default 0.85) so Windows desktop never freezes."""

    max_vram_fraction: float = 0.85

    def __post_init__(self) -> None:
        if not (0.1 <= self.max_vram_fraction <= 0.98):
            raise ValueError(f"max_vram_fraction must be in [0.1, 0.98], got {self.max_vram_fraction}")

    def clamp_vram_budget(self, total_vram_mb: int) -> int:
        if total_vram_mb <= 0:
            return 0
        return int(total_vram_mb * self.max_vram_fraction)


def main() -> int:
    cfg = VramSafetyConfig()
    assert cfg.max_vram_fraction == 0.85
    assert cfg.clamp_vram_budget(8192) == int(8192 * 0.85)
    print("VRAM_SAFETY_CONFIG_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
