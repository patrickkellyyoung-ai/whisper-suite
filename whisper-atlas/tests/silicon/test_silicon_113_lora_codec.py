"""Real BF16 PEFT weights survive codec transport and native CUDA execution."""
import io
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_silicon_102_lora_runtime import MODULE, write_adapter
from atlas.silicon.bf16_codec import compress_stream, iter_decompress_stream, cuda_exponent_histogram, exponent_histogram
from atlas.silicon.cli_compress import compress_safetensors, decompress_safetensors
from atlas.silicon.lora_runtime import LoRARuntime
from atlas.sources.safetensors_source import SafetensorsTensorSource


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("transport", ["tensor_chunks", "whole_file"])
def test_codec_restored_live_lora_matches_original_and_cpu_math(device, transport, tmp_path):
    assert torch.cuda.device_count() >= 2, "requires both live CUDA devices"
    a, b = write_adapter(tmp_path, torch.bfloat16)
    weights = tmp_path / "adapter_model.safetensors"
    restored = tmp_path / "restored.safetensors"
    original = weights.read_bytes()
    if transport == "whole_file":
        archive = tmp_path / "adapter.wsc"
        compress_safetensors(weights, archive, cuda_profile=True, device=device)
        decompress_safetensors(archive, restored)
    else:
        rebuilt = bytearray(original)
        with SafetensorsTensorSource(weights) as source:
            for info in source.list_tensors():
                view = source.read_tensor_view(info.name)
                try:
                    raw = bytes(view)
                finally:
                    view.release()
                cpu = exponent_histogram(raw, "bf16")
                gpu = cuda_exponent_histogram(raw, "bf16", device=device)
                assert (cpu == gpu).all()
                encoded = io.BytesIO()
                stats = compress_stream((raw[i:i + 3] for i in range(0, len(raw), 3)),
                                        encoded, dtype="bf16", block_elements=7)
                assert stats.blocks > 1
                dtype, blocks = iter_decompress_stream(io.BytesIO(encoded.getvalue()))
                decoded = b"".join(blocks)
                assert dtype == "bf16" and decoded == raw
                rebuilt[info.offset:info.offset + info.nbytes] = decoded
        restored.write_bytes(rebuilt)
    assert restored.read_bytes() == original
    x = torch.linspace(-2, 2, 64, device=f"cuda:{device}").reshape(2, 32)
    base = torch.linspace(-1, 1, 14, device=f"cuda:{device}").reshape(2, 7)
    with LoRARuntime.load(weights, device=device) as original_runtime:
        expected_gpu = original_runtime.apply(MODULE, x, base)
    with LoRARuntime.load(restored, device=device) as restored_runtime:
        actual = restored_runtime.apply(MODULE, x, base)
    torch.testing.assert_close(actual, expected_gpu, rtol=0, atol=0)
    expected_cpu = base.cpu().double() + 2 * (x.cpu().double() @ a.T @ b.T)
    torch.testing.assert_close(actual.cpu(), expected_cpu.float(), rtol=3e-5, atol=3e-5)
    assert weights.read_bytes() == original
    print(f"SILICON-113 cuda:{device} transport:{transport}: exact adapter bits and native outputs preserved")


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-113 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
