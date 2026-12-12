"""Epic 11 full Multi-GPU & Memory Efficiency verification suite."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.config import VramSafetyConfig
from tests.test_dual_gpu_parity import test_dual_gpu_split_parity
from tests.test_partial_offload import test_partial_cpu_gpu_offload_parity
from tests.test_pressure_eviction import test_pressure_eviction_model_a_before_model_b
from tests.test_profile_hotswitch import test_hot_profile_switch_cpu_to_dual_gpu


def test_epic11_all_suites() -> None:
    """Run placement, offload, pressure eviction, hotswitch, and VRAM safety ceiling."""
    cfg = VramSafetyConfig()
    assert cfg.clamp_vram_budget(8192) == int(8192 * 0.85)
    test_dual_gpu_split_parity()
    test_partial_cpu_gpu_offload_parity()
    test_pressure_eviction_model_a_before_model_b()
    test_hot_profile_switch_cpu_to_dual_gpu()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("EPIC11_MEMORY_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
