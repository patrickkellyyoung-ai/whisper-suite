import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.iq4_nl_cu import dequantize_iq4_nl, gemv_iq4_nl_f32


def test_real_iq4xs_gemv():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    out_f, in_f = 32, 256
    nb = out_f * (in_f // 32)
    d = torch.full((nb, 1), 0.04, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(0, 256, (nb, 16), dtype=torch.uint8)
    raw = torch.cat([d, qs], dim=1).contiguous().to(dev)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    w = dequantize_iq4_nl(raw, nb).view(out_f, in_f)
    y = gemv_iq4_nl_f32(raw, x, out_f, in_f)
    assert y.shape == (out_f,)
    assert torch.allclose(y, torch.mv(w, x), atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_real_iq4xs_gemv()
    print("SILICON-053 test_silicon_053_real_iq4xs PASSED")
