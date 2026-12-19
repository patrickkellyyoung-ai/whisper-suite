import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.iq2_cu import (
    dequantize_iq2_xxs,
    dequantize_iq2_xs,
    IQ2_XXS_BYTES_PER_BLOCK,
    IQ2_XS_BYTES_PER_BLOCK,
)


def test_iq2_dequant():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    num_blocks = 4
    d = torch.full((num_blocks, 1), 0.1, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(0, 256, (num_blocks, 64), dtype=torch.uint8)
    raw_xxs = torch.cat([d, qs], dim=1).contiguous().to(dev)
    assert raw_xxs.shape[1] == IQ2_XXS_BYTES_PER_BLOCK
    out_xxs = dequantize_iq2_xxs(raw_xxs, num_blocks)
    assert out_xxs.shape == (num_blocks * 256,)
    assert torch.isfinite(out_xxs).all()

    scales = torch.randint(0, 256, (num_blocks, 8), dtype=torch.uint8)
    raw_xs = torch.cat([d, qs, scales], dim=1).contiguous().to(dev)
    assert raw_xs.shape[1] == IQ2_XS_BYTES_PER_BLOCK
    out_xs = dequantize_iq2_xs(raw_xs, num_blocks)
    assert out_xs.shape == (num_blocks * 256,)
    assert torch.isfinite(out_xs).all()


if __name__ == "__main__":
    test_iq2_dequant()
    print("SILICON-033 iq2_cu PASSED")
