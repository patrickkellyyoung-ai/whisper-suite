import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q8_1_act_cu import quantize_f32_to_q8_1, Q8_1_BYTES_PER_BLOCK


def test_q8_1_act_quant():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    x = torch.randn(8, 64, device=dev, dtype=torch.float32)
    q8_1 = quantize_f32_to_q8_1(x)
    assert q8_1.shape == (8 * 64 // 32, Q8_1_BYTES_PER_BLOCK)
    assert q8_1.dtype == torch.uint8

    # Verify round-trip approximate reconstruction
    q8_cpu = q8_1.cpu()
    d = q8_cpu[:, :2].contiguous().view(torch.float16).to(torch.float32)
    qs = q8_cpu[:, 4:].contiguous().view(torch.int8).to(torch.float32)
    recon = (d * qs).reshape(8, 64)
    assert torch.allclose(recon, x.cpu(), atol=0.05)


if __name__ == "__main__":
    test_q8_1_act_quant()
    print("SILICON-036 q8_1_act_cu PASSED")
