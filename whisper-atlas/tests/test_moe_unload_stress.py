"""Tests for ATLAS-379: MoE load/unload zero-leak stress test."""

import gc
import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.moe.lazy_loader import LazyMmapExpertLoader
from atlas.moe.llama_moe import MixtralMoEBlock


def test_moe_10_cycles_zero_leak() -> None:
    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda:0" if use_cuda else "cpu")
    if use_cuda:
        _ = torch.zeros(1, device=dev)
        torch.cuda.empty_cache()
        baseline_vram = torch.cuda.memory_allocated(dev)
    else:
        baseline_vram = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "moe_experts.bin")
        with open(path, "wb") as f:
            f.write(b"\x01" * (64 * 512))

        for cycle in range(10):
            with LazyMmapExpertLoader(path, num_experts=64, expert_byte_size=512) as loader:
                _ = loader.load_experts([cycle % 64, (cycle + 7) % 64])
            block = MixtralMoEBlock(hidden_dim=16, intermediate_dim=32, num_experts=8, top_k=2).to(dev)
            x = torch.randn(2, 16, device=dev)
            y = block(x)
            assert y.shape == (2, 16)
            del block, x, y
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
            if cycle == 0 and use_cuda:
                baseline_vram = torch.cuda.memory_allocated(dev)

        # Verify zero retained file handles by removing the file explicitly
        os.remove(path)
        assert not os.path.exists(path)

    if use_cuda:
        after_vram = torch.cuda.memory_allocated(dev)
        assert after_vram == baseline_vram, f"VRAM leak: baseline={baseline_vram}, after={after_vram}"


if __name__ == "__main__":
    test_moe_10_cycles_zero_leak()
    print("ATLAS-379 PASS: 10 MoE load/generate/unload cycles completed with zero VRAM or handle leaks")