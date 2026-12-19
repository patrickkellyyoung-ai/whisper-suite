import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.quant_gemm_prefill import prefill_gemm_quant


def test_prefill_gemm_quant():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    M, N, K = 16, 4, 256
    num_blocks = N * (K // 256)
    d = torch.full((num_blocks, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    dmin = torch.full((num_blocks, 1), 0.02, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    scales = torch.randint(1, 32, (num_blocks, 12), dtype=torch.uint8)
    qs = torch.randint(0, 256, (num_blocks, 128), dtype=torch.uint8)
    raw = torch.cat([d, dmin, scales, qs], dim=1).contiguous().to(dev)

    x = torch.randn(M, K, device=dev, dtype=torch.float32)
    out = prefill_gemm_quant(raw, x, N, K, quant_type="q4_k")
    assert out.shape == (M, N)
    assert torch.isfinite(out).all()


if __name__ == "__main__":
    test_prefill_gemm_quant()
    print("SILICON-035 quant_gemm_prefill PASSED")
