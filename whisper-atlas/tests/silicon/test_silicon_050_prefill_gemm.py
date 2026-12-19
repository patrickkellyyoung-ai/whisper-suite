import sys
import time
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.quant_gemm_prefill import prefill_gemm_quant
from atlas.silicon.kernels.q4_k_cu import dequantize_q4_k


def test_prefill_gemm_m1_to_512():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    N, K = 32, 256
    nb = N * (K // 256)
    d = torch.full((nb, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    dmin = torch.full((nb, 1), 0.02, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    scales = torch.randint(1, 32, (nb, 12), dtype=torch.uint8)
    qs = torch.randint(0, 256, (nb, 128), dtype=torch.uint8)
    raw = torch.cat([d, dmin, scales, qs], dim=1).contiguous().to(dev)
    w_ref = dequantize_q4_k(raw, nb).view(N, K)

    for M in (1, 16, 128, 512):
        x = torch.randn(M, K, device=dev, dtype=torch.float32)
        t0 = time.perf_counter()
        out = prefill_gemm_quant(raw, x, N, K, quant_type="q4_k")
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        assert dt >= 0.0
        assert out.shape == (M, N)
        ref = torch.matmul(x.to(torch.float16), w_ref.to(torch.float16).t()).to(torch.float32)
        assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    test_prefill_gemm_m1_to_512()
    print("SILICON-050 test_silicon_050_prefill_gemm PASSED")
