import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.paged_kv import PagedKVCache


def test_paged_kv_scatter_gather():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    kv = PagedKVCache(num_blocks=8, block_size=4, num_kv_heads=2, head_dim=16, device=dev)
    ks = [torch.randn(2, 16, device=dev, dtype=torch.float32) for _ in range(6)]
    vs = [torch.randn(2, 16, device=dev, dtype=torch.float32) for _ in range(6)]
    for k, v in zip(ks, vs):
        kv.append_token(seq_id=1, k_vec=k, v_vec=v)

    gk, gv = kv.gather(seq_id=1)
    assert gk.shape == (6, 2, 16)
    assert torch.allclose(gk, torch.stack(ks, dim=0), atol=1e-6)
    assert torch.allclose(gv, torch.stack(vs, dim=0), atol=1e-6)


if __name__ == "__main__":
    test_paged_kv_scatter_gather()
    print("SILICON-064 paged_kv PASSED")
