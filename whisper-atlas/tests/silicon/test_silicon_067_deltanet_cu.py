import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.deltanet_cu import deltanet_step


def test_deltanet_step():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    H, D = 4, 32
    s_gpu = torch.randn(H, D, D, device=dev, dtype=torch.float32) * 0.1
    s_cpu = s_gpu.cpu().clone()

    q = torch.randn(H, D, device=dev, dtype=torch.float32)
    k = torch.randn(H, D, device=dev, dtype=torch.float32)
    v = torch.randn(H, D, device=dev, dtype=torch.float32)
    alpha = torch.full((H,), 0.9, device=dev, dtype=torch.float32)
    beta = torch.full((H,), 0.5, device=dev, dtype=torch.float32)

    o_gpu = deltanet_step(s_gpu, q, k, v, alpha, beta)
    o_cpu = deltanet_step(s_cpu, q.cpu(), k.cpu(), v.cpu(), alpha.cpu(), beta.cpu())
    assert torch.allclose(o_gpu.cpu(), o_cpu, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_gpu.cpu(), s_cpu, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_deltanet_step()
    print("SILICON-067 deltanet_cu PASSED")
