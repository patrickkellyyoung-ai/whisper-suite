import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q4_1_q5_0_cu import (
    dequantize_q4_1,
    gemv_q4_1_f32,
    dequantize_q5_0,
    gemv_q5_0_f32,
)


def test_q4_1_and_q5_0_kernels():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_f, in_f = 8, 64
    num_blocks = out_f * (in_f // 32)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    # Q4_1
    d = torch.full((num_blocks, 1), 0.1, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    m = torch.full((num_blocks, 1), -0.5, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    p4 = torch.randint(0, 256, (num_blocks, 16), dtype=torch.uint8)
    raw_q4_1 = torch.cat([d, m, p4], dim=1).contiguous().to(dev)
    w4_deq = dequantize_q4_1(raw_q4_1, num_blocks).view(out_f, in_f)
    y4_cu = gemv_q4_1_f32(raw_q4_1, x, out_f, in_f)
    assert torch.allclose(y4_cu, torch.mv(w4_deq, x), atol=1e-4, rtol=1e-4)

    # Q5_0
    qh = torch.randint(0, 256, (num_blocks, 4), dtype=torch.uint8)
    p5 = torch.randint(0, 256, (num_blocks, 16), dtype=torch.uint8)
    raw_q5_0 = torch.cat([d, qh, p5], dim=1).contiguous().to(dev)
    w5_deq = dequantize_q5_0(raw_q5_0, num_blocks).view(out_f, in_f)
    y5_cu = gemv_q5_0_f32(raw_q5_0, x, out_f, in_f)
    assert torch.allclose(y5_cu, torch.mv(w5_deq, x), atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_q4_1_and_q5_0_kernels()
    print("SILICON-023 q4_1_q5_0_cu PASSED")
