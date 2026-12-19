"""Real Qwen3.5-9B GGUF smoke through native quantized CUDA GEMV kernels."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
PROJECTS = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.q4_k_cu import dequantize_q4_k  # noqa: E402
from atlas.silicon.quant_linear import quant_linear  # noqa: E402
from atlas.silicon.ref_dequant import dequantize_q4_k as q4_k_reference  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

MODEL = Path(os.environ.get(
    "ATLAS_QWEN35_GGUF",
    str(PROJECTS / "Models" / "qwen3.5-9b-ud-q4-k-xl.gguf"),
))


def _device_u8(raw: bytes, device: torch.device) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native Qwen3.5 smoke needs CUDA")
@pytest.mark.skipif(not MODEL.is_file(), reason="Qwen3.5-9B GGUF is not installed")
def test_real_qwen35_embedding_and_layer0_swiglu_use_nvrtc_quant_gemv():
    token_id = 42
    with GgufTensorSource(MODEL, packed_quants=True) as source:
        metadata = source.metadata()
        assert metadata.get("general.architecture") == "qwen35"
        assert metadata["qwen35.embedding_length"] == 4096
        infos = {info.name: info for info in source.list_tensors()}
        embedding_info = infos["token_embd.weight"]
        assert embedding_info.dtype == "Q4_K"
        in_features, vocab = embedding_info.shape
        assert token_id < vocab
        embedding_bytes = in_features // 256 * 144
        view = source.read_tensor_view(embedding_info.name)
        embedding_raw = bytes(view[token_id * embedding_bytes:(token_id + 1) * embedding_bytes])
        view.release()
        projection_names = ("blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight")
        matrices = {}
        for name in projection_names:
            info = infos[name]
            matrices[name] = (tuple(info.shape), info.dtype, bytes(source.read_tensor_view(name)))
        assert matrices[projection_names[0]][1] == matrices[projection_names[1]][1] == "Q4_K"
        assert matrices[projection_names[2]][1] == "Q6_K"

    device = torch.device("cuda", 0)
    embedding_raw_cuda = _device_u8(embedding_raw, device)
    embedded = dequantize_q4_k(embedding_raw_cuda, in_features // 256)
    reference_embedding = torch.tensor(q4_k_reference(embedding_raw), dtype=torch.float32)
    assert torch.allclose(embedded.cpu(), reference_embedding, atol=1e-5, rtol=1e-5)
    hidden = embedded * (in_features ** 0.5)

    def project(name: str, expected_qtype: str) -> torch.Tensor:
        shape, qtype, payload = matrices[name]
        in_dim, out_dim = shape
        assert qtype == expected_qtype and in_dim == hidden.numel()
        weight = _device_u8(payload, device)
        return quant_linear(hidden, weight, qtype, out_features=out_dim, in_features=in_dim)

    gate = project("blk.0.ffn_gate.weight", "Q4_K")
    up = project("blk.0.ffn_up.weight", "Q4_K")
    activated = F.silu(gate) * up
    # Qwen3.5's intermediate width differs from hidden width, so project down
    # using the intermediate activation as the matrix input.
    down_shape, down_type, down_payload = matrices["blk.0.ffn_down.weight"]
    down_in, down_out = down_shape
    assert activated.numel() == down_in and down_out == hidden.numel()
    down_weight = _device_u8(down_payload, device)
    output = quant_linear(activated, down_weight, down_type, out_features=down_out, in_features=down_in)
    torch.cuda.synchronize(device)
    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()
    output_rms = float(output.square().mean().sqrt().cpu())
    assert output_rms > 1e-8
    print(f"[QWEN3.5 REAL GGUF PASS] {MODEL.name} cuda:0 "
          f"hidden={in_features} intermediate={activated.numel()} output_rms={output_rms:.3e}")


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-132 PASS: real Qwen3.5-9B GGUF native CUDA MLP")
    print("SILICON132_LIVE_QWEN35_OK")


if __name__ == "__main__":
    main()
