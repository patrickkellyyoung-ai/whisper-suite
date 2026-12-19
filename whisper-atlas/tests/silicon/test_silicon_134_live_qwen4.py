"""End-to-end real-model smoke for a Qwen4-35B-A3B GGUF expert layer."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
PROJECTS = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.quant.i_quants import dequantize_iq4_xs  # noqa: E402
from atlas.silicon.models.qwen_moe_runner import QwenMoeGgufRunner  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

MODEL = Path(os.environ.get(
    "ATLAS_QWEN4_GGUF",
    str(PROJECTS / "Models" / "Qwen4-35B-A3B-Heretic-IQ4_XS.gguf"),
))


@pytest.mark.skipif(not MODEL.is_file(), reason="Qwen4-35B-A3B GGUF is not installed")
def test_real_qwen4_gguf_embedding_runs_through_native_moe_layer():
    token_id = 42
    with GgufTensorSource(MODEL, packed_quants=True) as source:
        metadata = source.metadata()
        assert metadata.get("general.architecture") == "qwen4exp"
        assert metadata["qwen4exp.expert_count"] == 256
        assert metadata["qwen4exp.expert_used_count"] == 8
        infos = {item.name: item for item in source.list_tensors()}
        embedding = infos["token_embd.weight"]
        assert embedding.dtype == "IQ4_XS"
        in_features, vocab = embedding.shape
        assert token_id < vocab
        row_bytes = (in_features // 256) * 136
        view = source.read_tensor_view(embedding.name)
        row = bytes(view[token_id * row_bytes:(token_id + 1) * row_bytes])
        embedding_vector = dequantize_iq4_xs(row, in_features)
        view.release()
        assert embedding_vector.shape == (2048,)
        assert np.isfinite(embedding_vector).all()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with QwenMoeGgufRunner(MODEL, 0, device=device, max_gpu_experts=2) as runner:
        assert runner.hidden_size == 2048
        assert runner.config.num_experts == 256 and runner.config.top_k == 8
        hidden = torch.from_numpy(embedding_vector.copy()).to(runner.device).view(1, -1)
        output = runner.forward(hidden)
        if runner.device.type == "cuda":
            torch.cuda.synchronize(runner.device)
        assert output.shape == hidden.shape
        assert torch.isfinite(output).all()
        output_rms = float(output.float().square().mean().sqrt().cpu())
        assert output_rms > 1e-8
        assert runner.stats["route_calls"] == 1
        assert 1 <= runner.stats["ram_loads"] <= 8
        assert len(runner._hot) <= 2
        print(f"[QWEN4 REAL MODEL PASS] {MODEL.name} device={runner.device} "
              f"experts_loaded={runner.stats['ram_loads']} evictions={runner.stats['gpu_evictions']} "
              f"output_rms={output_rms:.3e}")


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-134 PASS: real Qwen4-35B-A3B GGUF routed expert smoke")
    print("SILICON134_LIVE_QWEN4_OK")


if __name__ == "__main__":
    main()
