import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kv_q8_cu import QuantizedKVCacheQ8


def test_kv_q8_cache():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    kv = QuantizedKVCacheQ8(num_kv_heads=2, head_dim=32, device=dev)
    ks = [torch.randn(2, 32, device=dev, dtype=torch.float32) for _ in range(4)]
    vs = [torch.randn(2, 32, device=dev, dtype=torch.float32) for _ in range(4)]
    for k, v in zip(ks, vs):
        kv.append(k, v)

    gk, gv = kv.gather()
    assert gk.shape == (4, 2, 32)
    assert torch.allclose(gk, torch.stack(ks, dim=0), atol=0.05)
    assert torch.allclose(gv, torch.stack(vs, dim=0), atol=0.05)


if __name__ == "__main__":
    test_kv_q8_cache()
    print("SILICON-065 kv_q8_cu PASSED")
