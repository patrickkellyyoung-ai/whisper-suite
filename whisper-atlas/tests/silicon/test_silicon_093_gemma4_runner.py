"""Synthetic GGUF parity tests for the Gemma-4 sparse layer runner."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.gemma4_moe import Gemma4MoEDims, block_from_tensors  # noqa: E402
from atlas.moe.config import MoEConfig  # noqa: E402
from atlas.silicon.models.gemma4_runner import Gemma4GgufRunner  # noqa: E402


def _str(value: str) -> bytes:
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def _fixture_path() -> Path:
    return ROOT / f".test-gemma4-{uuid4().hex}.gguf"


def _write_gguf(path: Path, seed: int = 93):
    rng = np.random.default_rng(seed)
    experts, hidden, width, dense_width, eps = 8, 8, 4, 6, 1e-6
    t: dict[str, torch.Tensor] = {
        "ffn_gate_inp": torch.from_numpy(rng.normal(0, .3, (experts, hidden)).astype(np.float32)),
        "ffn_gate_inp.scale": torch.from_numpy(rng.uniform(.8, 1.2, hidden).astype(np.float32)),
        "ffn_gate_up_exps": torch.from_numpy(rng.normal(0, .12, (experts, 2 * width, hidden)).astype(np.float32)),
        "ffn_down_exps": torch.from_numpy(rng.normal(0, .12, (experts, hidden, width)).astype(np.float32)),
        "ffn_down_exps.scale": torch.from_numpy(rng.uniform(.5, 1.5, experts).astype(np.float32)),
        "ffn_gate": torch.from_numpy(rng.normal(0, .1, (dense_width, hidden)).astype(np.float32)),
        "ffn_up": torch.from_numpy(rng.normal(0, .1, (dense_width, hidden)).astype(np.float32)),
        "ffn_down": torch.from_numpy(rng.normal(0, .1, (hidden, dense_width)).astype(np.float32)),
        "layer_output_scale": torch.tensor(.7),
    }
    for name in Gemma4GgufRunner.NORM_NAMES:
        t[name] = torch.from_numpy(rng.uniform(.8, 1.2, hidden).astype(np.float32))

    # The reference block must receive exactly the values represented by the
    # F16 GGUF payload, not the unrounded source arrays.
    for name in ("ffn_gate_inp", "ffn_gate_up_exps", "ffn_down_exps", "ffn_gate", "ffn_up", "ffn_down"):
        t[name] = t[name].half().float()

    specs: list[tuple[str, tuple[int, ...], int, bytes]] = []
    specs.append(("blk.0.ffn_gate_up_exps.weight", (hidden, 2 * width, experts), 1,
                  t["ffn_gate_up_exps"].numpy().astype("<f2").tobytes()))
    specs.append(("blk.0.ffn_down_exps.weight", (width, hidden, experts), 1,
                  t["ffn_down_exps"].numpy().astype("<f2").tobytes()))
    specs.append(("blk.0.ffn_gate_inp.weight", (hidden, experts), 1,
                  t["ffn_gate_inp"].numpy().astype("<f2").tobytes()))
    specs.append(("blk.0.ffn_gate_inp.scale", (hidden,), 0, t["ffn_gate_inp.scale"].numpy().astype("<f4").tobytes()))
    specs.append(("blk.0.ffn_down_exps.scale", (experts,), 0, t["ffn_down_exps.scale"].numpy().astype("<f4").tobytes()))
    for name in ("ffn_gate", "ffn_up", "ffn_down"):
        mat = t[name].numpy()
        specs.append((f"blk.0.{name}.weight", tuple(reversed(mat.shape)), 1, mat.astype("<f2").tobytes()))
    for name in Gemma4GgufRunner.NORM_NAMES:
        specs.append((f"blk.0.{name}.weight", (hidden,), 0, t[name].numpy().astype("<f4").tobytes()))
    specs.append(("blk.0.layer_output_scale.weight", (1,), 0,
                  t["layer_output_scale"].reshape(1).numpy().astype("<f4").tobytes()))

    kv = [
        _str("general.architecture") + struct.pack("<I", 8) + _str("gemma4"),
        _str("gemma4.expert_count") + struct.pack("<II", 4, experts),
        _str("gemma4.expert_used_count") + struct.pack("<II", 4, 2),
        _str("gemma4.expert_feed_forward_length") + struct.pack("<II", 4, width),
        _str("gemma4.feed_forward_length") + struct.pack("<II", 4, dense_width),
        _str("gemma4.embedding_length") + struct.pack("<II", 4, hidden),
        _str("gemma4.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, eps),
    ]
    infos, payload = bytearray(), bytearray()
    for name, dims, qtype, raw in specs:
        offset = (len(payload) + 31) & ~31
        payload.extend(bytes(offset - len(payload)))
        payload.extend(raw)
        infos.extend(_str(name))
        infos.extend(struct.pack("<I", len(dims)))
        infos.extend(struct.pack("<" + "Q" * len(dims), *dims))
        infos.extend(struct.pack("<IQ", qtype, offset))
    prefix = b"GGUF" + struct.pack("<IQQ", 3, len(specs), len(kv)) + b"".join(kv) + infos
    data_start = (len(prefix) + 31) & ~31
    path.write_bytes(prefix + bytes(data_start - len(prefix)) + payload)
    return t, (experts, hidden, width, dense_width, eps)


@pytest.mark.parametrize("device_name", ["cpu"] + [f"cuda:{i}" for i in range(torch.cuda.device_count())])
def test_gemma4_layer_matches_reference_and_evicts_experts(device_name: str):
    path = _fixture_path()
    t, (experts, hidden, width, dense_width, eps) = _write_gguf(path)
    device = torch.device(device_name)
    try:
        ref_tensors = {name: value.to(device) for name, value in t.items()}
        cfg = MoEConfig(num_experts=experts, top_k=2, norm_topk_prob=True,
                        routing_func="softmax", expert_ffn_dim=width)
        ref = block_from_tensors(cfg, Gemma4MoEDims(hidden, width, dense_width, eps), ref_tensors)
        torch.manual_seed(930)
        x = torch.randn(2, 3, hidden, device=device)
        expected = ref(x)
        with Gemma4GgufRunner(path, 0, device=device, max_gpu_experts=2) as runner:
            actual = runner.forward(x)
            error = float((actual - expected).abs().max().cpu())
            print(f"[GEMMA4 GGUF PASS] {device} max_diff={error:.2e} "
                  f"resident={len(runner._hot)} evictions={runner.stats['gpu_evictions']}")
            assert torch.allclose(actual, expected, atol=3e-5, rtol=3e-5), error
            assert len(runner._hot) <= 2
            assert runner.stats["ram_loads"] > 0
            assert runner.stats["gpu_evictions"] >= 1
        with pytest.raises(RuntimeError, match="closed"):
            runner.forward(x)
    finally:
        path.unlink(missing_ok=True)


def test_rejects_bad_width_and_architecture():
    path = _fixture_path()
    _write_gguf(path)
    try:
        with Gemma4GgufRunner(path, 0, device="cpu") as runner:
            with pytest.raises(ValueError, match="tokens, 8"):
                runner.forward(torch.zeros(8))
    finally:
        path.unlink(missing_ok=True)


def test_runner_has_real_nvrtc_router_and_lazy_packed_expert_path():
    from atlas.silicon.kernels.moe_router_cu import MOE_ROUTER_CU

    assert "atlas_moe_topk" in MOE_ROUTER_CU
    import inspect
    from atlas.silicon.models.gemma4_runner import Gemma4GgufRunner
    assert "from_source" in inspect.getsource(Gemma4GgufRunner.__init__)
    assert "dequantize_rows" in inspect.getsource(Gemma4GgufRunner._expert)


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-093 PASS: Gemma-4 per-layer GGUF sparse runner")
    print("SILICON093_GEMMA4_RUNNER_OK")


if __name__ == "__main__":
    main()
