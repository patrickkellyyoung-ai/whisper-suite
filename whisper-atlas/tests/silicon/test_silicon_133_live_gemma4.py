"""Native CUDA smoke of a real Gemma-4 26B-A4B GGUF MoE layer."""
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

from atlas.moe.gemma4_moe import gemma4_moe_config, rms_norm  # noqa: E402
from atlas.silicon.kernels.iq4_xs_cu import iq4_xs_gemv_cuda  # noqa: E402
from atlas.silicon.kernels.q5_1_cu import gemv_q5_1_f32  # noqa: E402
from atlas.silicon.kernels.q6_k_cu import dequantize_q6_k  # noqa: E402
from atlas.silicon.kernels.moe_router_cu import topk_softmax  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

MODEL = Path(os.environ.get(
    "ATLAS_GEMMA4_GGUF",
    str(PROJECTS / "Models" / "gemma-4-26B-A4B-it-abliterated.IQ4_XS.gguf"),
))


def _packed_cuda(raw: bytes, device: torch.device) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native Gemma-4 smoke needs CUDA")
@pytest.mark.skipif(not MODEL.is_file(), reason="Gemma-4 26B GGUF is not installed")
def test_real_gemma4_token_embedding_executes_dense_and_top8_moe_layer():
    token_id = 2
    layer = 0
    with GgufTensorSource(MODEL, packed_quants=True) as source:
        metadata = source.metadata()
        config, dims = gemma4_moe_config(metadata)
        assert (config.num_experts, config.top_k, dims.hidden, dims.expert_ff) == (128, 8, 2816, 704)
        infos = {info.name: info for info in source.list_tensors()}

        def raw(name: str) -> bytes:
            view = source.read_tensor_view(name)
            result = bytes(view)
            view.release()
            return result

        embedding_info = infos["token_embd.weight"]
        assert embedding_info.dtype == "Q6_K" and embedding_info.shape[0] == dims.hidden
        row_bytes = (dims.hidden // 256) * 210
        emb_view = source.read_tensor_view("token_embd.weight")
        emb = bytes(emb_view[token_id * row_bytes:(token_id + 1) * row_bytes])
        emb_view.release()
        dense_names = [f"blk.{layer}.ffn_{name}.weight" for name in ("gate", "up", "down")]
        dense = {name: raw(name) for name in dense_names}
        dense_types = {name: infos[name].dtype for name in dense_names}
        gate_up_name = f"blk.{layer}.ffn_gate_up_exps.weight"
        expert_down_name = f"blk.{layer}.ffn_down_exps.weight"
        gate_info, down_info = infos[gate_up_name], infos[expert_down_name]
        assert gate_info.dtype == "IQ4_XS" and down_info.dtype == "Q5_1"
        gate_expert_bytes = gate_info.shape[0] * gate_info.shape[1] // 256 * 136
        down_expert_bytes = down_info.shape[0] * down_info.shape[1] // 32 * 24
        gate_up_blob = source.read_tensor_view(gate_up_name)
        down_blob = source.read_tensor_view(expert_down_name)
        router = np.frombuffer(raw(f"blk.{layer}.ffn_gate_inp.weight"), dtype="<f4").reshape(
            config.num_experts, dims.hidden).copy()
        router_scale = np.frombuffer(raw(f"blk.{layer}.ffn_gate_inp.scale"), dtype="<f4").copy()
        expert_scales = np.frombuffer(raw(f"blk.{layer}.ffn_down_exps.scale"), dtype="<f4").copy()
        norms = {name: np.frombuffer(raw(f"blk.{layer}.{name}.weight"), dtype="<f4").copy()
                 for name in ("ffn_norm", "post_ffw_norm_1", "pre_ffw_norm_2",
                              "post_ffw_norm_2", "post_ffw_norm")}
        layer_scale = float(np.frombuffer(raw(f"blk.{layer}.layer_output_scale.weight"), dtype="<f4")[0])
        device = torch.device("cuda", 0)
        x = dequantize_q6_k(_packed_cuda(emb, device), dims.hidden // 256) * (dims.hidden ** 0.5)
        normed_router = torch.rsqrt(x.float().square().mean() + dims.eps) * x.float()
        router_input = normed_router * torch.from_numpy(router_scale).to(device) * (dims.hidden ** -0.5)
        logits = router_input @ torch.from_numpy(router).to(device).T
        route_weights, expert_ids = topk_softmax(logits.view(1, -1).contiguous(), config.top_k, renormalize=True)
        selected_experts: dict[int, tuple[bytes, bytes]] = {}
        for slot in range(config.top_k):
            expert = int(expert_ids[0, slot].item())
            gu_start, gu_end = expert * gate_expert_bytes, (expert + 1) * gate_expert_bytes
            dn_start, dn_end = expert * down_expert_bytes, (expert + 1) * down_expert_bytes
            selected_experts[expert] = (bytes(gate_up_blob[gu_start:gu_end]), bytes(down_blob[dn_start:dn_end]))
        gate_up_blob.release()
        down_blob.release()

    norms_gpu = {name: torch.from_numpy(value).to(device) for name, value in norms.items()}
    gate_in = rms_norm(x, norms_gpu["ffn_norm"], dims.eps)

    def xs_gemv(name: str, values: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        assert dense_types[name] == "IQ4_XS"
        return iq4_xs_gemv_cuda(dense[name], values, rows, cols, device=device)

    dense_gate = xs_gemv(dense_names[0], gate_in, dims.dense_ff, dims.hidden)
    dense_up = xs_gemv(dense_names[1], gate_in, dims.dense_ff, dims.hidden)
    dense_hidden = F.gelu(dense_gate, approximate="tanh") * dense_up
    dense_down = dense_names[2]
    assert dense_types[dense_down] == "Q5_1"
    dense_out = gemv_q5_1_f32(_packed_cuda(dense[dense_down], device), dense_hidden,
                              dims.hidden, dims.dense_ff)
    dense_out = rms_norm(dense_out, norms_gpu["post_ffw_norm_1"], dims.eps)

    moe_input = rms_norm(x, norms_gpu["pre_ffw_norm_2"], dims.eps)
    moe = torch.zeros(dims.hidden, dtype=torch.float32, device=device)
    for slot in range(config.top_k):
        expert = int(expert_ids[0, slot].item())
        gate_raw, down_raw = selected_experts[expert]
        fused = iq4_xs_gemv_cuda(gate_raw, moe_input, 2 * dims.expert_ff,
                                 dims.hidden, device=device)
        gate, up = fused.split(dims.expert_ff)
        expert_hidden = F.gelu(gate, approximate="tanh") * up
        expert_out = gemv_q5_1_f32(_packed_cuda(down_raw, device),
                                   expert_hidden, dims.hidden, dims.expert_ff)
        moe += expert_out * float(expert_scales[expert]) * route_weights[0, slot]
    moe = rms_norm(moe, norms_gpu["post_ffw_norm_2"], dims.eps)
    combined = rms_norm(dense_out + moe, norms_gpu["post_ffw_norm"], dims.eps)
    result = (x + combined) * layer_scale
    torch.cuda.synchronize(device)
    assert result.shape == (dims.hidden,) and torch.isfinite(result).all()
    result_rms = float(result.square().mean().sqrt().cpu())
    assert result_rms > 1e-8
    print(f"[GEMMA4 REAL GGUF PASS] {MODEL.name} cuda:0 routed={config.top_k}/{config.num_experts} "
          f"result_rms={result_rms:.3e}")


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-133 PASS: real Gemma-4 26B MoE layer NVRTC smoke")
    print("SILICON133_LIVE_GEMMA4_OK")


if __name__ == "__main__":
    main()
