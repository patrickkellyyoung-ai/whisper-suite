import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.gpu_p2p import can_access_peer, transfer_activation, roundtrip_activation


def test_gpu_p2p_transfer():
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        x = torch.randn(64, 128, device="cuda:0", dtype=torch.float32)
        y, stats = transfer_activation(x, "cuda:1")
        assert y.device == torch.device("cuda:1")
        assert torch.allclose(x.cpu(), y.cpu(), atol=1e-6)
        assert stats.num_bytes == x.numel() * x.element_size()

        back, rstats = roundtrip_activation(x, "cuda:1")
        assert back.device == torch.device("cuda:0")
        assert torch.allclose(x, back, atol=1e-6)
        assert len(rstats) == 2
    elif torch.cuda.is_available():
        x = torch.randn(32, 64, device="cuda:0", dtype=torch.float32)
        y, stats = transfer_activation(x, "cpu")
        assert y.device == torch.device("cpu")
        assert torch.allclose(x.cpu(), y)
    else:
        x = torch.randn(16, 32, device="cpu", dtype=torch.float32)
        y, stats = transfer_activation(x, "cpu")
        assert stats.mode == "same_device"
        assert torch.allclose(x, y)
    assert isinstance(can_access_peer(0, 1), bool)


if __name__ == "__main__":
    test_gpu_p2p_transfer()
    print("SILICON-007 gpu_p2p PASSED")
