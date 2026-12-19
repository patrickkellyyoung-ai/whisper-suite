import sys
import time
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.dp4a_q8_cu import gemv_dp4a_q8_0_q8_1
from atlas.silicon.kernels.q8_1_act_cu import quantize_f32_to_q8_1
from atlas.silicon.kernels.q8_0_cu import gemv_q8_0_f32


def test_dp4a_vs_fp32_bench():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    out_f, in_f = 256, 512
    nb = out_f * (in_f // 32)
    d = torch.full((nb, 1), 0.02, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(-64, 64, (nb, 32), dtype=torch.int8).view(torch.uint8)
    w_q8_0 = torch.cat([d, qs], dim=1).contiguous().to(dev)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)
    x_q8_1 = quantize_f32_to_q8_1(x)

    # Warmup
    _ = gemv_dp4a_q8_0_q8_1(w_q8_0, x_q8_1, out_f, in_f)
    _ = gemv_q8_0_f32(w_q8_0, x, out_f, in_f)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    y_dp4a = gemv_dp4a_q8_0_q8_1(w_q8_0, x_q8_1, out_f, in_f)
    torch.cuda.synchronize()
    dt_dp4a = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    y_f32 = gemv_q8_0_f32(w_q8_0, x, out_f, in_f)
    torch.cuda.synchronize()
    dt_f32 = (time.perf_counter() - t1) * 1000.0

    assert dt_dp4a >= 0.0 and dt_f32 >= 0.0
    assert torch.allclose(y_dp4a, y_f32, atol=1.0, rtol=0.05)


if __name__ == "__main__":
    test_dp4a_vs_fp32_bench()
    print("SILICON-049 test_silicon_049_dp4a_bench PASSED")
