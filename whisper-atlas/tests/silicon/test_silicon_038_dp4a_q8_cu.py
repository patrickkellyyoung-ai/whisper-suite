import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.dp4a_q8_cu import gemv_dp4a_q8_0_q8_1
from atlas.silicon.kernels.q8_1_act_cu import quantize_f32_to_q8_1
from atlas.silicon.kernels.q8_0_cu import dequantize_q8_0


def test_dp4a_q8_gemv():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    out_f, in_f = 16, 64
    num_blocks = out_f * (in_f // 32)
    d = torch.full((num_blocks, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(-64, 64, (num_blocks, 32), dtype=torch.int8).view(torch.uint8)
    w_q8_0 = torch.cat([d, qs], dim=1).contiguous().to(dev)

    x = torch.randn(in_f, device=dev, dtype=torch.float32)
    x_q8_1 = quantize_f32_to_q8_1(x)

    y_dp4a = gemv_dp4a_q8_0_q8_1(w_q8_0, x_q8_1, out_f, in_f)
    w_f32 = dequantize_q8_0(w_q8_0, num_blocks).view(out_f, in_f)
    y_ref = torch.mv(w_f32, x)
    assert torch.allclose(y_dp4a, y_ref, atol=0.5, rtol=0.05)


if __name__ == "__main__":
    test_dp4a_q8_gemv()
    print("SILICON-038 dp4a_q8_cu PASSED")
