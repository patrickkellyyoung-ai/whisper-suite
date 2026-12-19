import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q3_k_cu import dequantize_q3_k, gemv_q3_k_f32, Q3_K_BYTES_PER_BLOCK


def test_q3_k_dequant_and_gemv():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    out_f, in_f = 4, 256
    num_blocks = out_f * (in_f // 256)
    hmask = torch.randint(0, 256, (num_blocks, 32), dtype=torch.uint8)
    qs = torch.randint(0, 256, (num_blocks, 64), dtype=torch.uint8)
    scales = torch.randint(0, 256, (num_blocks, 12), dtype=torch.uint8)
    d = torch.full((num_blocks, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    raw = torch.cat([hmask, qs, scales, d], dim=1).contiguous().to(dev)
    assert raw.shape[1] == Q3_K_BYTES_PER_BLOCK

    x = torch.randn(in_f, device=dev, dtype=torch.float32)
    w_deq = dequantize_q3_k(raw, num_blocks).view(out_f, in_f)
    y_cu = gemv_q3_k_f32(raw, x, out_f, in_f)
    y_ref = torch.mv(w_deq, x)
    assert torch.allclose(y_cu, y_ref, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_q3_k_dequant_and_gemv()
    print("SILICON-028 q3_k_cu PASSED")
