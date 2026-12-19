import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.gguf_gpu_loader import upload_packed_blocks


def test_gguf_gpu_loader():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    raw = bytes(range(68))
    gt = upload_packed_blocks("blk.0.attn_q.weight", "q8_0", (2, 32), raw, device=dev)
    assert gt.qtype == "q8_0"
    assert gt.num_bytes == 68
    assert gt.device_data.dtype == torch.uint8
    assert gt.device_data.device == torch.device(dev)
    assert bytes(gt.device_data.cpu().tolist()) == raw


if __name__ == "__main__":
    test_gguf_gpu_loader()
    print("SILICON-043 gguf_gpu_loader PASSED")
