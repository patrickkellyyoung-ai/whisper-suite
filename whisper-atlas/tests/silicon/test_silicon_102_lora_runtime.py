import gc
import json
import struct
import sys
import weakref
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas.silicon.lora_runtime import LoRARuntime
from atlas.silicon.gguf_gpu_loader import upload_packed_blocks
from atlas.silicon.quant_linear import quant_linear
from atlas.sources.gguf_source import GgufTensorSource

MODULE = "model.layers.0.self_attn.q_proj"


def write_adapter(folder, dtype):
    generator = torch.Generator().manual_seed(102)
    a = torch.randn(3, 32, generator=generator).to(dtype)
    b = torch.randn(7, 3, generator=generator).to(dtype)
    dtype_name = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}[dtype]
    header, payload = {}, bytearray()
    for component, values in (("A", a), ("B", b)):
        raw = values.view(torch.uint8).numpy().tobytes()
        header[f"base_model.model.{MODULE}.lora_{component}.weight"] = {
            "dtype": dtype_name, "shape": list(values.shape), "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload.extend(raw)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    weights = folder / "adapter_model.safetensors"
    weights.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    (folder / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": 3, "lora_alpha": 6, "bias": "none"}))
    return a.float().double(), b.float().double()


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_real_peft_load_native_updates_and_release(device, dtype, tmp_path):
    assert torch.cuda.device_count() >= 2, "requires both live CUDA devices"
    a, b = write_adapter(tmp_path, dtype)
    with LoRARuntime.load(tmp_path, device=device) as runtime:
        x = torch.linspace(-2, 2, 2 * 5 * 32, device=f"cuda:{device}").reshape(2, 5, 32)
        base = torch.linspace(-1, 1, 2 * 5 * 7, device=f"cuda:{device}").reshape(2, 5, 7)
        before = base.cpu().clone()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.device(device), torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.default_stream(device))
            actual = runtime.apply(MODULE, x, base)
        stream.synchronize()
        expected = before.double() + 2 * (x.cpu().double() @ a.T @ b.T)
        torch.testing.assert_close(actual.cpu(), expected.float(), rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(base.cpu(), before, rtol=0, atol=0)
        references = [weakref.ref(tensor) for pair in runtime._modules.values() for tensor in (pair.a, pair.b)]
    gc.collect()
    assert all(reference() is None for reference in references)
    with pytest.raises(ValueError, match="closed"):
        runtime.apply(MODULE, x, base)


def test_real_gguf_quantized_base_plus_native_lora(tmp_path):
    a, b = write_adapter(tmp_path, torch.float32)
    name, payload, decoded = b"blk.0.attn_q.weight", bytearray(), []
    for row in range(7):
        quantized = [((row * 7 + i) % 31) - 15 for i in range(32)]
        payload.extend(struct.pack("<e32b", 0.125, *quantized))
        decoded.append([0.125 * value for value in quantized])
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    header += struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 32, 7, 8, 0)
    path = tmp_path / "base.gguf"
    path.write_bytes(header + b"\0" * (-len(header) % 32) + payload)
    with GgufTensorSource(path) as source:
        view = source.read_tensor_view(name.decode())
        try:
            packed = upload_packed_blocks(name.decode(), "q8_0", (32, 7), view, device="cuda:0")
        finally:
            view.release()
    x = torch.arange(32, device="cuda:0", dtype=torch.float32) / 32
    base = quant_linear(x, packed.device_data, "q8_0", out_features=7, in_features=32)
    with LoRARuntime.load(tmp_path, device=0) as runtime:
        actual = runtime.apply(MODULE, x, base)
    xx = x.cpu().double()
    expected = torch.tensor(decoded, dtype=torch.float64) @ xx + 2 * (b @ (a @ xx))
    torch.testing.assert_close(actual.cpu(), expected.float(), rtol=3e-5, atol=3e-5)
    print("SILICON-102: real GGUF Q8_0 base projection + native PEFT LoRA matched CPU-double oracle")


def test_configuration_and_gpu_budget_errors(tmp_path):
    write_adapter(tmp_path, torch.float32)
    with pytest.raises(ValueError, match="budget"):
        LoRARuntime.load(tmp_path, max_adapter_bytes=1)
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"r": 4, "lora_alpha": 6}))
    with pytest.raises(ValueError, match="rank"):
        LoRARuntime.load(tmp_path)
    config.write_text(json.dumps({"r": 3, "lora_alpha": 6, "use_dora": True}))
    with pytest.raises(ValueError, match="unsupported"):
        LoRARuntime.load(tmp_path)
    config.unlink()
    with pytest.raises(FileNotFoundError, match="configuration"):
        LoRARuntime.load(tmp_path)
    with LoRARuntime.load(tmp_path, alpha=6) as runtime:
        with pytest.raises(KeyError, match="not loaded"):
            runtime.apply("missing", torch.ones(32, device="cuda"), torch.ones(7, device="cuda"))


def test_incomplete_real_adapter_pair_is_rejected_and_unmapped(tmp_path):
    write_adapter(tmp_path, torch.float32)
    weights = tmp_path / "adapter_model.safetensors"
    raw = weights.read_bytes()
    (header_size,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + header_size])
    del header[f"base_model.model.{MODULE}.lora_B.weight"]
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    weights.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + header_size:8 + header_size + 3 * 32 * 4])
    with pytest.raises(ValueError, match="A/B pair"):
        LoRARuntime.load(tmp_path)
    weights.unlink()


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-102 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
