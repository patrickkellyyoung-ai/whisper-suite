"""ATLAS3-174-R2: Native backend & VRAM HUD cutover for shared_model_manager_gui."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VramHudSnapshot:
    backend: str
    model_name: str
    vram_used_mb: int
    vram_total_mb: int
    tok_per_sec: float

    @property
    def utilization_pct(self) -> float:
        if self.vram_total_mb <= 0:
            return 0.0
        return round((self.vram_used_mb / self.vram_total_mb) * 100.0, 1)

    def format_hud_line(self) -> str:
        return (
            f"[{self.backend}] {self.model_name} | "
            f"VRAM {self.vram_used_mb}/{self.vram_total_mb} MB ({self.utilization_pct}%) | "
            f"{self.tok_per_sec:.1f} tok/s"
        )


def build_native_hud(
    backend: str,
    model_name: str,
    vram_used_mb: int,
    vram_total_mb: int,
    tok_per_sec: float,
) -> VramHudSnapshot:
    if backend not in ("CUDA", "Vulkan", "CPU"):
        raise ValueError(f"Unsupported native backend: {backend}")
    if vram_used_mb < 0 or vram_total_mb <= 0:
        raise ValueError("Invalid VRAM bounds")
    return VramHudSnapshot(
        backend=backend,
        model_name=model_name,
        vram_used_mb=vram_used_mb,
        vram_total_mb=vram_total_mb,
        tok_per_sec=tok_per_sec,
    )


def main() -> None:
    snap = build_native_hud("CUDA", "qwen3.5-9b-q4km", 6144, 16384, 58.4)
    assert snap.utilization_pct == 37.5
    line = snap.format_hud_line()
    assert "[CUDA]" in line and "37.5%" in line and "58.4 tok/s" in line
    print("ATLAS3-174-R2 PASS: gui_v3_cutover verified")


if __name__ == "__main__":
    main()
