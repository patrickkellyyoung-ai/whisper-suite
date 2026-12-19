import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q6_k_cu import dequantize_q6_k, gemv_q6_k_f32, Q6_K_BYTES_PER_BLOCK


def test_q6_k_dequant_and_gemv():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_f, in_f = 4, 256
    num_blocks = out_f * (in_f // 256)
    ql = torch.randint(0, 256, (num_blocks, 128), dtype=torch.uint8)
    qh = torch.randint(0, 256, (num_blocks, 64), dtype=torch.uint8)
    scales = torch.randint(1, 32, (num_blocks, 16), dtype=torch.uint8)
    d = torch.full((num_blocks, 1), 0.02, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    raw = torch.cat([ql, qh, scales, d], dim=1).contiguous().to(dev)
    assert raw.shape[1] == Q6_K_BYTES_PER_BLOCK

    x = torch.randn(in_f, device=dev, dtype=torch.float32)
    w_deq = dequantize_q6_k(raw, num_blocks).view(out_f, in_f)
    y_cu = gemv_q6_k_f32(raw, x, out_f, in_f)
    y_ref = torch.mv(w_deq, x)
    assert torch.allclose(y_cu, y_ref, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_q6_k_dequant_and_gemv()
    print("SILICON-027 q6_k_cu PASSED")
