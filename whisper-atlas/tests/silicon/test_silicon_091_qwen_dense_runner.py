"""CPU and optional CUDA checks against the committed tiny Qwen2 GGUF fixture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.models.qwen_dense_runner import QwenDenseRunner, QwenDenseRunnerError

FIXTURE = ROOT / "fixtures" / "golden_qwen2_tiny" / "model_f32.gguf"
REFERENCE = json.loads((FIXTURE.parent / "reference_outputs.json").read_text(encoding="utf-8"))


def test_full_qwen2_gguf_cpu_logits_and_greedy_generation() -> None:
    with QwenDenseRunner(FIXTURE, device="cpu") as runner:
        prompt = REFERENCE["prompt_ids"]
        logits = runner.logits(prompt)
        assert logits.shape == (len(prompt), REFERENCE["logits_shape"][-1])
        assert torch.isfinite(logits).all()
        top5 = torch.topk(logits[-1], 5).indices.tolist()
        assert top5 == REFERENCE["last_token_top5_ids"]
        assert runner.generate(prompt, 8)[len(prompt):] == REFERENCE["expected_greedy_next_8"]
    with pytest.raises(RuntimeError, match="closed"):
        runner.logits([1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
@pytest.mark.parametrize("device", ["cuda:0", "cuda:1"])
def test_qwen2_gguf_cuda_forward_matches_cpu_greedy(device: str) -> None:
    if torch.cuda.device_count() < int(device[-1]) + 1:
        pytest.skip(f"{device} unavailable")
    prompt = REFERENCE["prompt_ids"]
    with QwenDenseRunner(FIXTURE, device=device) as runner:
        logits = runner.logits(prompt)
        assert logits.is_cuda and torch.isfinite(logits).all()
        assert torch.topk(logits[-1], 5).indices.tolist() == REFERENCE["last_token_top5_ids"]
        assert runner.generate(prompt, 8)[len(prompt):] == REFERENCE["expected_greedy_next_8"]


def test_rejects_non_qwen_and_invalid_generation_count() -> None:
    with pytest.raises(QwenDenseRunnerError, match="unsupported dense Qwen"):
        QwenDenseRunner(FIXTURE, device="cpu", arch="llama")
    with QwenDenseRunner(FIXTURE, device="cpu") as runner:
        with pytest.raises(ValueError, match="nonnegative"):
            runner.generate([1], -1)


def main() -> int:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-091 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
