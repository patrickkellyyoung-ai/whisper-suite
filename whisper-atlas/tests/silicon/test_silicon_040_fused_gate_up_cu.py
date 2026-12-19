import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.fused_gate_up_cu import fused_gate_up_q8_0
from atlas.silicon.kernels.q8_0_cu import gemv_q8_0_f32


def _rand_q8_0(out_f: int, in_f: int, dev: str) -> torch.Tensor:
    nb = out_f * (in_f // 32)
    d = torch.full((nb, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(-64, 64, (nb, 32), dtype=torch.int8).view(torch.uint8)
    return torch.cat([d, qs], dim=1).contiguous().to(dev)


def test_fused_gate_up_q8_0():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    out_f, in_f = 32, 64
    wg = _rand_q8_0(out_f, in_f, dev)
    wu = _rand_q8_0(out_f, in_f, dev)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    out = fused_gate_up_q8_0(wg, wu, x, out_f, in_f)
    ref = F.silu(gemv_q8_0_f32(wg, x, out_f, in_f)) * gemv_q8_0_f32(wu, x, out_f, in_f)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_fused_gate_up_q8_0()
    print("SILICON-040 fused_gate_up_cu PASSED")
