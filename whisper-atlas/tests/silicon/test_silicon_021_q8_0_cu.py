import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q8_0_cu import dequantize_q8_0, gemv_q8_0_f32, Q8_0_BYTES_PER_BLOCK


def _make_q8_0_blocks(w_f32: torch.Tensor) -> torch.Tensor:
    out_f, in_f = w_f32.shape
    blocks = w_f32.view(-1, 32)
    max_abs = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    d = (max_abs / 127.0).to(torch.float16)
    qs = torch.round(blocks / d.to(torch.float32)).clamp(-127, 127).to(torch.int8)
    d_u8 = d.view(torch.uint8).view(-1, 2)
    qs_u8 = qs.view(torch.uint8).view(-1, 32)
    return torch.cat([d_u8, qs_u8], dim=1).contiguous()


def test_q8_0_dequant_and_gemv():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_f, in_f = 16, 64
    w = torch.randn(out_f, in_f, dtype=torch.float32)
    raw = _make_q8_0_blocks(w).to(dev)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    w_deq = dequantize_q8_0(raw, out_f * (in_f // 32)).view(out_f, in_f)
    assert torch.allclose(w_deq.cpu(), w, atol=0.05)

    y_cu = gemv_q8_0_f32(raw, x, out_f, in_f)
    y_ref = torch.mv(w_deq, x)
    assert torch.allclose(y_cu, y_ref, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    test_q8_0_dequant_and_gemv()
    print("SILICON-021 q8_0_cu PASSED")
