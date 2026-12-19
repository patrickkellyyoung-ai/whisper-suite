import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q2_k_cu import dequantize_q2_k, gemv_q2_k_f32
from atlas.silicon.kernels.q3_k_cu import dequantize_q3_k, gemv_q3_k_f32
from atlas.silicon.kernels.q4_k_cu import dequantize_q4_k, gemv_q4_k_f32
from atlas.silicon.kernels.q5_k_cu import dequantize_q5_k, gemv_q5_k_f32
from atlas.silicon.kernels.q6_k_cu import dequantize_q6_k, gemv_q6_k_f32


def test_all_k_quants_accuracy():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    out_f, in_f = 4, 256
    nb = out_f * (in_f // 256)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    d = torch.full((nb, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    dmin = torch.full((nb, 1), 0.02, dtype=torch.float16).view(torch.uint8).view(-1, 2)

    # Q2_K
    raw2 = torch.cat([torch.randint(0, 256, (nb, 16), dtype=torch.uint8), torch.randint(0, 256, (nb, 64), dtype=torch.uint8), d, dmin], dim=1).contiguous().to(dev)
    assert torch.allclose(gemv_q2_k_f32(raw2, x, out_f, in_f), torch.mv(dequantize_q2_k(raw2, nb).view(out_f, in_f), x), atol=1e-4, rtol=1e-4)

    # Q3_K
    raw3 = torch.cat([torch.randint(0, 256, (nb, 32), dtype=torch.uint8), torch.randint(0, 256, (nb, 64), dtype=torch.uint8), torch.randint(0, 256, (nb, 12), dtype=torch.uint8), d], dim=1).contiguous().to(dev)
    assert torch.allclose(gemv_q3_k_f32(raw3, x, out_f, in_f), torch.mv(dequantize_q3_k(raw3, nb).view(out_f, in_f), x), atol=1e-4, rtol=1e-4)

    # Q4_K
    raw4 = torch.cat([d, dmin, torch.randint(1, 32, (nb, 12), dtype=torch.uint8), torch.randint(0, 256, (nb, 128), dtype=torch.uint8)], dim=1).contiguous().to(dev)
    assert torch.allclose(gemv_q4_k_f32(raw4, x, out_f, in_f), torch.mv(dequantize_q4_k(raw4, nb).view(out_f, in_f), x), atol=1e-4, rtol=1e-4)

    # Q5_K
    raw5 = torch.cat([d, dmin, torch.randint(1, 32, (nb, 12), dtype=torch.uint8), torch.randint(0, 256, (nb, 32), dtype=torch.uint8), torch.randint(0, 256, (nb, 128), dtype=torch.uint8)], dim=1).contiguous().to(dev)
    assert torch.allclose(gemv_q5_k_f32(raw5, x, out_f, in_f), torch.mv(dequantize_q5_k(raw5, nb).view(out_f, in_f), x), atol=1e-4, rtol=1e-4)

    # Q6_K
    raw6 = torch.cat([torch.randint(0, 256, (nb, 128), dtype=torch.uint8), torch.randint(0, 256, (nb, 64), dtype=torch.uint8), torch.randint(1, 32, (nb, 16), dtype=torch.uint8), d], dim=1).contiguous().to(dev)
    assert torch.allclose(gemv_q6_k_f32(raw6, x, out_f, in_f), torch.mv(dequantize_q6_k(raw6, nb).view(out_f, in_f), x), atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_all_k_quants_accuracy()
    print("SILICON-047 test_silicon_047_k_quants PASSED")
