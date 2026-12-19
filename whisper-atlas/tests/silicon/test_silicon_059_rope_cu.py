import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.rope_cu import apply_rope


def test_rope_neox_and_normal():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    x = torch.randn(4, 64, device=dev, dtype=torch.float32)

    for neox in (True, False):
        y_gpu = apply_rope(x, pos=7, theta=10000.0, freq_scale=1.0, neox_style=neox)
        y_cpu = apply_rope(x.cpu(), pos=7, theta=10000.0, freq_scale=1.0, neox_style=neox)
        assert torch.allclose(y_gpu.cpu(), y_cpu, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    test_rope_neox_and_normal()
    print("SILICON-059 rope_cu PASSED")
