import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q4_0_cu import dequantize_q4_0, gemv_q4_0_f32


def _make_q4_0_blocks(w_f32: torch.Tensor) -> torch.Tensor:
    blocks = w_f32.view(-1, 32)
    max_abs = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    d = (max_abs / 7.0).to(torch.float16)
    q = torch.round(blocks / d.to(torch.float32)).clamp(-8, 7).to(torch.int32) + 8
    lo = q[:, :16].to(torch.uint8)
    hi = q[:, 16:].to(torch.uint8)
    packed = lo | (hi << 4)
    d_u8 = d.view(torch.uint8).view(-1, 2)
    return torch.cat([d_u8, packed], dim=1).contiguous()


def test_q4_0_dequant_and_gemv():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_f, in_f = 16, 64
    w = torch.randn(out_f, in_f, dtype=torch.float32)
    raw = _make_q4_0_blocks(w).to(dev)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    w_deq = dequantize_q4_0(raw, out_f * (in_f // 32)).view(out_f, in_f)
    assert torch.allclose(w_deq.cpu(), w, atol=0.6)

    y_cu = gemv_q4_0_f32(raw, x, out_f, in_f)
    y_ref = torch.mv(w_deq, x)
    assert torch.allclose(y_cu, y_ref, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_q4_0_dequant_and_gemv()
    print("SILICON-022 q4_0_cu PASSED")
