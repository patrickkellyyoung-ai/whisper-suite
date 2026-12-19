import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.lm_head_cu import lm_head_project_topk


def test_lm_head_project_topk():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    vocab_size, hidden_dim = 128, 64
    nb = vocab_size * (hidden_dim // 32)
    d = torch.full((nb, 1), 0.05, dtype=torch.float16).view(torch.uint8).view(-1, 2)
    qs = torch.randint(-64, 64, (nb, 32), dtype=torch.int8).view(torch.uint8)
    w = torch.cat([d, qs], dim=1).contiguous().to(dev)
    x = torch.randn(hidden_dim, device=dev, dtype=torch.float32)

    logits, vals, idx = lm_head_project_topk(w, x, vocab_size, hidden_dim, top_k=16)
    assert logits.shape == (vocab_size,)
    assert vals.shape == (16,)
    assert idx.shape == (16,)
    assert torch.all(vals[:-1] >= vals[1:])


if __name__ == "__main__":
    test_lm_head_project_topk()
    print("SILICON-041 lm_head_cu PASSED")
