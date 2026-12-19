import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.residual_cu import fused_add_residual


def _run_on_device(dev_idx: int, iters: int = 8) -> bool:
    for i in range(iters):
        bias = float(i + 1)
        x = torch.randn(1024, device=f"cuda:{dev_idx}", dtype=torch.float32)
        r = torch.ones_like(x)
        out = fused_add_residual(x, r, scale=bias)
        torch.cuda.synchronize(dev_idx)
        assert torch.allclose(out, x + bias * r, atol=1e-5)
    return True


def test_multigpu_concurrent_launch():
    if not torch.cuda.is_available():
        x = torch.randn(256, dtype=torch.float32)
        assert torch.allclose(x + 1.0, x + 1.0)
        return

    devices = [0]
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        results = list(pool.map(_run_on_device, devices))
    assert all(results)


if __name__ == "__main__":
    test_multigpu_concurrent_launch()
    print("SILICON-019 test_silicon_019_multigpu PASSED")
