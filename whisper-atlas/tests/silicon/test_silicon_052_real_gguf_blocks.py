import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.gguf_gpu_loader import upload_packed_blocks
from atlas.silicon.quant_linear import quant_linear


def test_real_gguf_blocks_load_and_gemv():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_f, in_f = 16, 256
    nb = out_f * (in_f // 256)
    d = torch.full((nb, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    dmin = torch.full((nb, 1), 0.02, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    scales = torch.randint(1, 32, (nb, 12), dtype=torch.uint8)
    qs = torch.randint(0, 256, (nb, 128), dtype=torch.uint8)
    raw_bytes = torch.cat([d, dmin, scales, qs], dim=1).contiguous().numpy().tobytes()

    gt = upload_packed_blocks("blk.0.attn_q.weight", "q4_k", (out_f, in_f), raw_bytes, device=dev)
    assert gt.num_bytes == nb * 144

    x = torch.randn(in_f, device=dev, dtype=torch.float32)
    y = quant_linear(x, gt.device_data, "q4_k", out_features=out_f, in_features=in_f)
    assert y.shape == (out_f,)
    assert torch.isfinite(y).all()


if __name__ == "__main__":
    test_real_gguf_blocks_load_and_gemv()
    print("SILICON-052 test_silicon_052_real_gguf_blocks PASSED")
