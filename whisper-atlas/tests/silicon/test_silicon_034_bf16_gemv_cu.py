import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.bf16_gemv_cu import gemv_bf16_f32, gemv_fp16_f32


def test_bf16_and_fp16_gemv():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    M, N, K = 4, 32, 64
    x = torch.randn(M, K, device=dev, dtype=torch.float32)

    w_bf16 = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    y_bf16 = gemv_bf16_f32(w_bf16, x)
    ref_bf16 = torch.matmul(x, w_bf16.to(torch.float32).t())
    assert torch.allclose(y_bf16, ref_bf16, atol=1e-4, rtol=1e-4)

    w_fp16 = torch.randn(N, K, device=dev, dtype=torch.float16)
    y_fp16 = gemv_fp16_f32(w_fp16, x)
    ref_fp16 = torch.matmul(x, w_fp16.to(torch.float32).t())
    assert torch.allclose(y_fp16, ref_fp16, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_bf16_and_fp16_gemv()
    print("SILICON-034 bf16_gemv_cu PASSED")
