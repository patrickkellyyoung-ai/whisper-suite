"""Hot profile switch test (CPU -> Dual-GPU) without re-registering or copying weights."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.nocopy_audit import NoCopyAudit
from atlas.profiles import PlacementOverride, apply_placement_override


def test_hot_profile_switch_cpu_to_dual_gpu() -> None:
    """Switch execution profile from CPU to Dual-GPU without duplicate files."""
    fixtures_dir = ROOT / "fixtures" / "golden_llama_tiny"
    with NoCopyAudit(fixtures_dir) as audit_ctx:
        cpu_plan = apply_placement_override(32, PlacementOverride(gpu_layers=0))
        assert cpu_plan["gpu_layers"] == 0
        assert cpu_plan["cpu_layers"] == 32

        dual_gpu_plan = apply_placement_override(32, PlacementOverride(gpu_layers=32, split=[0.5, 0.5]))
        assert dual_gpu_plan["gpu_layers"] == 32
        assert dual_gpu_plan["cpu_layers"] == 0
        assert dual_gpu_plan["split"] == [0.5, 0.5]

    assert audit_ctx.report is not None
    assert audit_ctx.report.violations == []
    assert audit_ctx.report.suspected_copies == []


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("PROFILE_HOTSWITCH_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
