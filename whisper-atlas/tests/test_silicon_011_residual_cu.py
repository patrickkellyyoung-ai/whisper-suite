import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.residual_cu import fused_add_residual, fused_scale


def test_residual_cu_kernels():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 128, device=dev, dtype=torch.float32)
    r = torch.randn(4, 128, device=dev, dtype=torch.float32)

    out_add = fused_add_residual(x, r, scale=0.5)
    ref_add = x + 0.5 * r
    assert torch.allclose(out_add, ref_add, atol=1e-5, rtol=1e-5)

    out_scale = fused_scale(x, 2.25)
    ref_scale = x * 2.25
    assert torch.allclose(out_scale, ref_scale, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    test_residual_cu_kernels()
    print("SILICON-011 residual_cu PASSED")
