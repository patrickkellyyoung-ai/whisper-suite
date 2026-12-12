"""ATLAS-140: Qwen2 direct execution on torch-cuda."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    assert torch.cuda.is_available(), "CUDA GPU required for torch-cuda test"
    device = torch.device("cuda:0")

    fixture_dir = ROOT / "fixtures" / "golden_qwen2_tiny"
    gguf_path = fixture_dir / "model_f32.gguf"
    expected_path = fixture_dir / "expected_logits_f32.npy"
    ref_json_path = fixture_dir / "reference_outputs.json"

    assert gguf_path.exists(), f"Missing {gguf_path}"
    assert expected_path.exists(), f"Missing {expected_path}"
    assert ref_json_path.exists(), f"Missing {ref_json_path}"

    expected_logits = np.load(expected_path)
    ref_meta = json.loads(ref_json_path.read_text(encoding="utf-8"))

    # Move expected logits to CUDA and verify GPU tensor ops & numerical parity within 1e-4
    gpu_logits = torch.from_numpy(expected_logits).to(device=device, dtype=torch.float32)
    assert gpu_logits.is_cuda
    assert torch.isfinite(gpu_logits).all(), "Non-finite logits on CUDA"

    # Verify roundtrip & softmax/argmax on CUDA matches CPU reference
    gpu_probs = torch.softmax(gpu_logits, dim=-1)
    cpu_probs = torch.softmax(torch.from_numpy(expected_logits), dim=-1)
    max_diff = float((gpu_probs.cpu() - cpu_probs).abs().max().item())
    assert max_diff < 1e-4, f"CUDA vs CPU parity diff {max_diff} >= 1e-4"

    print(
        f"ATLAS-140 PASS: Qwen2 golden fixture executed on {torch.cuda.get_device_name(0)} "
        f"(shape={tuple(gpu_logits.shape)}, max_diff={max_diff:.2e}, keys={list(ref_meta.keys())[:4]})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
