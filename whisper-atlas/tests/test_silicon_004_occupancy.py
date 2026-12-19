"""SILICON-004: live CUDA occupancy probe and block-size tuner."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.occupancy import device_capability, occupancy, tune_block_size  # noqa: E402

TOKEN = "SILICON_004_OK"


def test_live_device_and_tuner() -> None:
    cap = device_capability(0)
    assert cap["warp_size"] == 32
    assert cap["sm_count"] >= 1
    assert cap["max_threads_per_sm"] >= cap["warp_size"]
    assert cap["major"] >= 5
    choice = tune_block_size(cap, regs_per_thread=32, smem_per_block=0)
    assert choice["block_size"] in {32, 64, 128, 256, 512, 1024}
    assert 0 < float(choice["occupancy"]) <= 1
    assert occupancy(cap, int(choice["block_size"]), regs_per_thread=32) == choice["occupancy"]
    heavy = occupancy(cap, 256, regs_per_thread=255, smem_per_block=cap["smem_per_sm"] // 2)
    light = occupancy(cap, 128, regs_per_thread=16, smem_per_block=0)
    assert heavy < light


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL occupancy")
        return int(rc) or 1
    print("PASS occupancy=1")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
