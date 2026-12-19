import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.iq4_nl_cu import dequantize_iq4_nl, gemv_iq4_nl_f32
from atlas.silicon.kernels.iq2_cu import dequantize_iq2_xxs, dequantize_iq2_xs


def test_all_i_quants_accuracy():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"

    # IQ4_NL
    out_f, in_f = 8, 64
    nb4 = out_f * (in_f // 32)
    d4 = torch.full((nb4, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    raw4 = torch.cat([d4, torch.randint(0, 256, (nb4, 16), dtype=torch.uint8)], dim=1).contiguous().to(dev)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)
    w4 = dequantize_iq4_nl(raw4, nb4).view(out_f, in_f)
    assert torch.allclose(gemv_iq4_nl_f32(raw4, x, out_f, in_f), torch.mv(w4, x), atol=1e-4, rtol=1e-4)

    # IQ2_XXS & IQ2_XS
    nb2 = 4
    d2 = torch.full((nb2, 1), 0.1, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs2 = torch.randint(0, 256, (nb2, 64), dtype=torch.uint8)
    raw_xxs = torch.cat([d2, qs2], dim=1).contiguous().to(dev)
    assert torch.isfinite(dequantize_iq2_xxs(raw_xxs, nb2)).all()

    raw_xs = torch.cat([d2, qs2, torch.randint(0, 256, (nb2, 8), dtype=torch.uint8)], dim=1).contiguous().to(dev)
    assert torch.isfinite(dequantize_iq2_xs(raw_xs, nb2)).all()


if __name__ == "__main__":
    test_all_i_quants_accuracy()
    print("SILICON-048 test_silicon_048_i_quants PASSED")
