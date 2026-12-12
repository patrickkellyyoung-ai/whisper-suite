"""Epic 10 Native CUDA verification & profiling report."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.hardware import detect_cuda_gpus
from tests.test_native_cuda_oom import test_oversized_allocation_raises_oom_and_falls_back
from tests.test_three_way_parity import test_three_way_logits_parity


def test_nvidia_smi_probe() -> None:
    """Verify nvidia-smi hardware probe if available."""
    gpus = detect_cuda_gpus()
    assert isinstance(gpus, list)
    if shutil.which("nvidia-smi"):
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert res.returncode == 0


def test_epic10_suite_integration() -> None:
    """Run Epic 10 OOM fallback and three-way parity checks."""
    test_oversized_allocation_raises_oom_and_falls_back()
    test_three_way_logits_parity()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("EPIC10_NATIVE_CUDA_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
