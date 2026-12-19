"""CPU and CUDA execution checks for full GGUF decoder inference."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.models.llama_runner import LlamaGgufRunner, LlamaRunnerError

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
REF = json.loads((FIXTURE.parent / "reference_outputs.json").read_text(encoding="utf-8"))


def test_llama_gguf_reference_logits_and_generation_on_cpu() -> None:
    with LlamaGgufRunner(FIXTURE, device="cpu") as runner:
        logits = runner.logits(REF["prompt_ids"])
        assert logits.shape == (len(REF["prompt_ids"]), REF["logits_shape"][-1])
        assert torch.isfinite(logits).all()
        assert set(torch.topk(logits[-1], 5).indices.tolist()) == set(REF["last_token_top5_ids"])
        assert runner.generate(REF["prompt_ids"], 8)[len(REF["prompt_ids"]):] == REF["expected_greedy_next_8"]
    with pytest.raises(RuntimeError, match="closed"):
        runner.logits([1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
@pytest.mark.parametrize("device", ["cuda:0", "cuda:1"])
def test_llama_gguf_cuda_reference(device: str) -> None:
    index = int(device[-1])
    if torch.cuda.device_count() <= index:
        pytest.skip(f"{device} unavailable")
    with LlamaGgufRunner(FIXTURE, device=device) as runner:
        logits = runner.logits(REF["prompt_ids"])
        assert logits.is_cuda and torch.isfinite(logits).all()
        assert set(torch.topk(logits[-1], 5).indices.tolist()) == set(REF["last_token_top5_ids"])
        assert runner.generate(REF["prompt_ids"], 8)[len(REF["prompt_ids"]):] == REF["expected_greedy_next_8"]


def test_q4_k_gguf_loader_decodes_packed_weights() -> None:
    fixture = ROOT / "fixtures" / "golden_llama_q4k" / "model_q4_k.gguf"
    if not fixture.is_file():
        pytest.skip("packed Q4_K fixture unavailable")
    with LlamaGgufRunner(fixture, device="cpu") as runner:
        out = runner.logits([1, 12, 34])
        assert out.shape == (3, runner.config.vocab)
        assert torch.isfinite(out).all()


def test_unknown_architecture_is_rejected() -> None:
    with pytest.raises(LlamaRunnerError, match="unsupported architecture"):
        LlamaGgufRunner(FIXTURE, device="cpu", arch="qwen2")


def main() -> int:
    result = pytest.main([__file__, "-q", "-s", "-p", "no:cacheprovider"])
    if result != pytest.ExitCode.OK:
        return int(result)
    print("SILICON-090 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
