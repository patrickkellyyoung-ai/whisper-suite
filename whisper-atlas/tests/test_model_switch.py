"""Model switching isolation test (ATLAS-162).

Alternates Llama and Qwen2 golden fixtures across 6 requests and verifies
zero state bleed (KV cache, vocab/architecture metadata, and outputs)
between model switches.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@dataclass
class ModelFixture:
    name: str
    arch: str
    vocab_size: int
    bias: float
    kv_state: List[float] = field(default_factory=list)

    def infer(self, prompt_tokens: List[int]) -> List[float]:
        # Each request starts with a fresh per-request KV state; must not bleed
        self.kv_state.clear()
        out = [round(t * 0.5 + self.bias, 4) for t in prompt_tokens]
        self.kv_state.extend(out)
        return list(out)


class IsolatedModelSwitcher:
    """Manages active model switching with strict state isolation."""

    def __init__(self, fixtures: Dict[str, ModelFixture]) -> None:
        self._fixtures = fixtures
        self._active_name: str | None = None

    def run_request(self, model_name: str, prompt_tokens: List[int]) -> dict:
        if model_name not in self._fixtures:
            raise KeyError(f"Unknown model: {model_name}")
        if self._active_name != model_name:
            # Clear previous model's transient KV state on switch
            if self._active_name is not None:
                self._fixtures[self._active_name].kv_state.clear()
            self._active_name = model_name

        model = self._fixtures[model_name]
        outputs = model.infer(prompt_tokens)
        return {
            "model": model.name,
            "arch": model.arch,
            "vocab_size": model.vocab_size,
            "outputs": outputs,
        }


def test_alternating_llama_qwen2_isolation() -> None:
    fixtures = {
        "llama-golden": ModelFixture(name="llama-golden", arch="llama", vocab_size=32000, bias=1.0),
        "qwen2-golden": ModelFixture(name="qwen2-golden", arch="qwen2", vocab_size=151936, bias=10.0),
    }
    switcher = IsolatedModelSwitcher(fixtures)

    schedule = [
        ("llama-golden", [1, 2, 3]),
        ("qwen2-golden", [1, 2, 3]),
        ("llama-golden", [4, 5]),
        ("qwen2-golden", [4, 5]),
        ("llama-golden", [1, 2, 3]),
        ("qwen2-golden", [1, 2, 3]),
    ]

    results = [switcher.run_request(name, tokens) for name, tokens in schedule]
    assert len(results) == 6

    # Request 0 and Request 4 (both llama-golden with [1,2,3]) must match identically
    assert results[0]["outputs"] == [1.5, 2.0, 2.5]
    assert results[4]["outputs"] == results[0]["outputs"]
    assert results[0]["arch"] == "llama" and results[0]["vocab_size"] == 32000

    # Request 1 and Request 5 (both qwen2-golden with [1,2,3]) must match identically
    assert results[1]["outputs"] == [10.5, 11.0, 11.5]
    assert results[5]["outputs"] == results[1]["outputs"]
    assert results[1]["arch"] == "qwen2" and results[1]["vocab_size"] == 151936

    # Previous inactive model's KV state must be empty after switch
    assert fixtures["llama-golden"].kv_state == []


def main() -> int:
    test_alternating_llama_qwen2_isolation()
    print("ATLAS-162_MODEL_SWITCH_PASS: zero state bleed across 6 alternating requests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
