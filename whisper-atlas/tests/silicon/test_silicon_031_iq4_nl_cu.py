import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.iq4_nl_cu import dequantize_iq4_nl, gemv_iq4_nl_f32, IQ4_NL_BYTES_PER_BLOCK


def test_iq4_nl_dequant_and_gemv():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    out_f, in_f = 16, 64
    num_blocks = out_f * (in_f // 32)
    d = torch.full((num_blocks, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(0, 256, (num_blocks, 16), dtype=torch.uint8)
    raw = torch.cat([d, qs], dim=1).contiguous().to(dev)
    assert raw.shape[1] == IQ4_NL_BYTES_PER_BLOCK

    x = torch.randn(in_f, device=dev, dtype=torch.float32)
    w_deq = dequantize_iq4_nl(raw, num_blocks).view(out_f, in_f)
    y_cu = gemv_iq4_nl_f32(raw, x, out_f, in_f)
    y_ref = torch.mv(w_deq, x)
    assert torch.allclose(y_cu, y_ref, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_iq4_nl_dequant_and_gemv()
    print("SILICON-031 iq4_nl_cu PASSED")
