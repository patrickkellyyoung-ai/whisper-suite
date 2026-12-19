import sys
from pathlib import Path
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.nvrtc_driver import get_driver
from atlas.silicon.gpu_p2p import transfer_activation
from atlas.silicon.kernels.residual_cu import fused_add_residual, fused_scale


def test_track1_no_llama_cpp():
    silicon_dir = ROOT / "atlas" / "silicon"
    assert silicon_dir.exists()
    for py_file in silicon_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore").lower()
        assert "llama-server" not in text, f"Forbidden llama-server ref in {py_file}"


def test_track1_nvrtc_and_kernels():
    if torch.cuda.is_available():
        _ = get_driver()
        dev = "cuda:0"
    else:
        dev = "cpu"

    x = torch.randn(32, 64, device=dev, dtype=torch.float32)
    r = torch.randn(32, 64, device=dev, dtype=torch.float32)
    assert torch.allclose(fused_add_residual(x, r, 0.5), x + 0.5 * r, atol=1e-5)
    assert torch.allclose(fused_scale(x, 3.0), x * 3.0, atol=1e-5)

    y, stats = transfer_activation(x, "cpu")
    assert y.device == torch.device("cpu")
    assert torch.allclose(x.cpu(), y)
    assert stats.num_bytes == x.numel() * x.element_size()


if __name__ == "__main__":
    test_track1_no_llama_cpp()
    test_track1_nvrtc_and_kernels()
    print("SILICON-020 test_silicon_020_track1_gate PASSED")
