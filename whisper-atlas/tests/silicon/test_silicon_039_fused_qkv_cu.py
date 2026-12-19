import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.fused_qkv_cu import fused_qkv_q8_0
from atlas.silicon.kernels.q8_0_cu import gemv_q8_0_f32


def _rand_q8_0(out_f: int, in_f: int, dev: str) -> torch.Tensor:
    nb = out_f * (in_f // 32)
    d = torch.full((nb, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(-64, 64, (nb, 32), dtype=torch.int8).view(torch.uint8)
    return torch.cat([d, qs], dim=1).contiguous().to(dev)


def test_fused_qkv_q8_0():
    if not torch.cuda.is_available():
        return
    dev = "cuda:0"
    dim_q, dim_kv, in_f = 32, 16, 64
    wq = _rand_q8_0(dim_q, in_f, dev)
    wk = _rand_q8_0(dim_kv, in_f, dev)
    wv = _rand_q8_0(dim_kv, in_f, dev)
    x = torch.randn(in_f, device=dev, dtype=torch.float32)

    q, k, v = fused_qkv_q8_0(wq, wk, wv, x, dim_q, dim_kv, in_f)
    assert torch.allclose(q, gemv_q8_0_f32(wq, x, dim_q, in_f), atol=1e-4)
    assert torch.allclose(k, gemv_q8_0_f32(wk, x, dim_kv, in_f), atol=1e-4)
    assert torch.allclose(v, gemv_q8_0_f32(wv, x, dim_kv, in_f), atol=1e-4)


if __name__ == "__main__":
    test_fused_qkv_q8_0()
    print("SILICON-039 fused_qkv_cu PASSED")
