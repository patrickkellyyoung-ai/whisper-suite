import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.quant_linear import quant_linear


def test_quant_linear_dispatcher():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_f, in_f = 16, 64
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    # Q8_0
    nb = out_f * (in_f // 32)
    d = torch.full((nb, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(-64, 64, (nb, 32), dtype=torch.int8).view(torch.uint8)
    w_q8 = torch.cat([d, qs], dim=1).contiguous().to(dev)
    y_q8 = quant_linear(x, w_q8, "q8_0", out_features=out_f, in_features=in_f)
    assert y_q8.shape == (out_f,)

    # BF16 & FP16
    w_bf16 = torch.randn(out_f, in_f, device=dev, dtype=torch.bfloat16)
    y_bf16 = quant_linear(x, w_bf16, "bf16")
    assert y_bf16.shape == (out_f,)

    w_fp16 = torch.randn(out_f, in_f, device=dev, dtype=torch.float16)
    y_fp16 = quant_linear(x, w_fp16, "fp16")
    assert y_fp16.shape == (out_f,)


if __name__ == "__main__":
    test_quant_linear_dispatcher()
    print("SILICON-042 quant_linear PASSED")
