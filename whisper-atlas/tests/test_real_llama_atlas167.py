"""Numerical and boundary tests for the local real-GGUF cutover smoke."""
from __future__ import annotations

from pathlib import Path

import pytest

from atlas.native.cutover.test_real_llama import DEFAULT_MODEL, run_smoke

ROOT = Path(__file__).resolve().parents[1]


def test_quantized_llama_gguf_matches_golden_logits_and_greedy_tokens():
    report = run_smoke(DEFAULT_MODEL)
    assert report["ok"] is True
    assert report["architecture"] == "llama"
    assert report["logits_shape"] == [5, 256]
    assert report["oracle_max_abs"] < 1e-4
    assert report["greedy_tokens"] == [91] * 8
    assert report["deterministic"] and report["source_unchanged"]


def test_rejects_non_llama_mistral_architecture_before_loading_weights():
    qwen = ROOT / "fixtures" / "golden_qwen2_tiny" / "model_f32.gguf"
    with pytest.raises(ValueError, match="expected Llama/Mistral"):
        run_smoke(qwen, token_count=1)


@pytest.mark.parametrize("token_count", [0, 65])
def test_token_limit_is_validated(token_count):
    with pytest.raises(ValueError, match="token_count"):
        run_smoke(DEFAULT_MODEL, token_count=token_count)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("ATLAS3_167_R2_TESTS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
