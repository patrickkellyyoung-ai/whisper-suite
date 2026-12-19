"""GGUF load, routing, expert offload and numeric tests for SILICON-092."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.models.qwen_moe_runner import QwenMoeGgufRunner  # noqa: E402


def _string(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _make_gguf(path: Path, seed: int = 92):
    rng = np.random.default_rng(seed)
    experts, hidden, width = 8, 8, 12
    matrices = {
        "blk.0.ffn_gate_exps.weight": (rng.standard_normal((experts, width, hidden)) * 0.12).astype("<f2"),
        "blk.0.ffn_up_exps.weight": (rng.standard_normal((experts, width, hidden)) * 0.12).astype("<f2"),
        "blk.0.ffn_down_exps.weight": (rng.standard_normal((experts, hidden, width)) * 0.12).astype("<f2"),
    }
    router = (rng.standard_normal((experts, hidden)) * 0.4).astype("<f2")
    specs = []
    for name, matrix in matrices.items():
        dims = (hidden, width, experts) if "down" not in name else (width, hidden, experts)
        specs.append((name, dims, matrix.tobytes()))
    specs.append(("blk.0.ffn_gate_inp.weight", (hidden, experts), router.tobytes()))

    kv = [
        _string("general.architecture") + struct.pack("<I", 8) + _string("qwen3moe"),
        _string("qwen3moe.expert_count") + struct.pack("<II", 4, experts),
        _string("qwen3moe.expert_used_count") + struct.pack("<II", 4, 2),
    ]
    tensor_infos, payload = bytearray(), bytearray()
    for name, dims, raw in specs:
        offset = (len(payload) + 31) & ~31
        payload.extend(bytes(offset - len(payload)))
        payload.extend(raw)
        tensor_infos.extend(_string(name))
        tensor_infos.extend(struct.pack("<I", len(dims)))
        tensor_infos.extend(struct.pack("<" + "Q" * len(dims), *dims))
        tensor_infos.extend(struct.pack("<IQ", 1, offset))
    prefix = b"GGUF" + struct.pack("<IQQ", 3, len(specs), len(kv)) + b"".join(kv) + tensor_infos
    data_start = (len(prefix) + 31) & ~31
    path.write_bytes(prefix + bytes(data_start - len(prefix)) + payload)
    return matrices, router


def _reference(x: torch.Tensor, mats: dict[str, np.ndarray], router: np.ndarray) -> torch.Tensor:
    router_w = torch.from_numpy(router.astype(np.float32))
    gate = torch.from_numpy(mats["blk.0.ffn_gate_exps.weight"].astype(np.float32))
    up = torch.from_numpy(mats["blk.0.ffn_up_exps.weight"].astype(np.float32))
    down = torch.from_numpy(mats["blk.0.ffn_down_exps.weight"].astype(np.float32))
    flat = x.reshape(-1, x.shape[-1]).cpu().float()
    prob = torch.softmax(flat @ router_w.T, dim=-1)
    topw, topi = torch.topk(prob, 2, dim=-1)
    topw = topw / topw.sum(-1, keepdim=True)
    out = torch.zeros_like(flat)
    for token in range(flat.shape[0]):
        for slot in range(2):
            eid = int(topi[token, slot])
            token_h = flat[token:token + 1].half()
            g = F.linear(token_h, gate[eid].half())
            u = F.linear(token_h, up[eid].half())
            y = F.linear(F.silu(g) * u, down[eid].half()).float()
            out[token] += topw[token, slot] * y[0]
    return out.reshape_as(x).to(x.dtype)


def _fixture_path() -> Path:
    return ROOT / f".test-qwen-moe-{uuid4().hex}.gguf"


@pytest.mark.parametrize("device_name", ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())])
def test_gguf_qwen_moe_routes_and_runs_with_bounded_expert_cache(device_name: str):
    path = _fixture_path()
    mats, router = _make_gguf(path)
    device = torch.device(device_name)
    try:
        with QwenMoeGgufRunner(path, 0, device=device, max_gpu_experts=2) as runner:
            assert runner.config.arch == "qwen3moe"
            assert runner.config.num_experts == 8 and runner.config.top_k == 2
            x = torch.randn(3, 8, generator=torch.Generator().manual_seed(33), dtype=torch.float32).to(device)
            actual = runner.forward(x)
            expected = _reference(x.cpu(), mats, router).to(device)
            assert actual.shape == x.shape
            assert torch.allclose(actual, expected, atol=2e-4, rtol=2e-4)
            # Touch distinct experts through the cold mmap-backed RAM path.
            for expert in range(5):
                runner._materialize_expert(expert)
            assert len(runner._hot) <= 2
            assert runner.stats["ram_loads"] >= 3
            assert runner.stats["gpu_evictions"] >= 1
            assert runner.stats["route_calls"] == 1
        with pytest.raises(RuntimeError, match="closed"):
            runner.forward(torch.zeros(1, 8, device=device))
    finally:
        path.unlink(missing_ok=True)


def test_bad_hidden_width_is_rejected():
    path = _fixture_path()
    _make_gguf(path)
    try:
        with QwenMoeGgufRunner(path, 0, device="cpu") as runner:
            with pytest.raises(ValueError, match="hidden_size=8"):
                runner.forward(torch.zeros(1, 7))
    finally:
        path.unlink(missing_ok=True)


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-092 PASS: Qwen MoE GGUF routing with lazy RAM expert offload")
    print("SILICON092_QWEN_MOE_RUNNER_OK")


if __name__ == "__main__":
    main()
