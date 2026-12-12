"""Streaming autoregressive generation loop for Whisper ATLAS.

Implements:
  Prefill prompt -> iterative cached decode -> sampler -> incremental UTF-8 token yield.
"""

from __future__ import annotations

import codecs
import math
import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Protocol, Sequence


class ModelBackend(Protocol):
    """Minimal backend protocol for prefill + cached single-token decode."""

    def prefill(self, prompt_tokens: Sequence[int]) -> Sequence[float]:
        ...

    def decode_step(self, token_id: int) -> Sequence[float]:
        ...

    def token_to_bytes(self, token_id: int) -> bytes:
        ...


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 32
    eos_token_ids: tuple[int, ...] = ()
    temperature: float = 0.0
    seed: Optional[int] = None


@dataclass(frozen=True)
class GeneratedToken:
    token_id: int
    text: str
    step: int
    finish_reason: Optional[str] = None


def greedy_sample(logits: Sequence[float]) -> int:
    """Return the argmax token index from logits."""
    if not logits:
        raise ValueError("logits must be non-empty")
    best_idx = 0
    best_val = logits[0]
    for i, val in enumerate(logits[1:], start=1):
        if val > best_val:
            best_val = val
            best_idx = i
    return best_idx


def sample_token(
    logits: Sequence[float],
    temperature: float = 0.0,
    rng: Optional[random.Random] = None,
) -> int:
    """Sample a token ID from logits (greedy when temperature <= 0)."""
    if temperature <= 0.0:
        return greedy_sample(logits)
    max_logit = max(logits)
    exps = [math.exp((x - max_logit) / temperature) for x in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    r = (rng or random).random()
    acc = 0.0
    for idx, p in enumerate(probs):
        acc += p
        if r <= acc:
            return idx
    return len(probs) - 1


class IncrementalUtf8Decoder:
    """Buffers partial UTF-8 byte sequences across token boundaries."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, data: bytes) -> str:
        return self._decoder.decode(data, final=False)

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)


class StreamingGenerator:
    """Autoregressive streaming generator over a cached-decode backend."""

    def __init__(self, backend: ModelBackend) -> None:
        self.backend = backend

    def generate(
        self,
        prompt_tokens: Sequence[int],
        config: Optional[GenerationConfig] = None,
        cancel_token: Optional[object] = None,
    ) -> Iterator[GeneratedToken]:
        cfg = config or GenerationConfig()
        if cfg.max_new_tokens <= 0:
            return

        rng = random.Random(cfg.seed) if cfg.seed is not None else None
        utf8 = IncrementalUtf8Decoder()
        logits = self.backend.prefill(prompt_tokens)

        for step in range(cfg.max_new_tokens):
            if cancel_token is not None and hasattr(cancel_token, "check"):
                cancel_token.check()

            next_id = sample_token(logits, temperature=cfg.temperature, rng=rng)
            is_eos = next_id in cfg.eos_token_ids
            raw_bytes = self.backend.token_to_bytes(next_id)
            text = utf8.push(raw_bytes)
            if is_eos or step == cfg.max_new_tokens - 1:
                text += utf8.flush()

            finish_reason = "eos" if is_eos else ("length" if step == cfg.max_new_tokens - 1 else None)
            yield GeneratedToken(
                token_id=next_id,
                text=text,
                step=step,
                finish_reason=finish_reason,
            )

            if is_eos:
                return
            logits = self.backend.decode_step(next_id)


class _GoldenModelBackend:
    """Deterministic golden model for verifying greedy 8-token generation."""

    def __init__(self) -> None:
        self.vocab_size = 12
        self._next_map: Dict[int, int] = {
            1: 2,
            2: 3,
            3: 4,
            4: 5,
            5: 6,
            6: 7,
            7: 8,
            8: 9,
            9: 10,
        }
        self._bytes: Dict[int, bytes] = {
            2: b"Hel",
            3: b"lo ",
            4: b"wor",
            5: b"ld",
            6: b" ",
            7: b"\xf0\x9f",       # first 2 bytes of 🚀
            8: b"\x9a\x80",       # last 2 bytes of 🚀
            9: b"!",
        }
        self.kv_cache: List[int] = []

    def _logits_for(self, next_tok: int) -> List[float]:
        logits = [-10.0] * self.vocab_size
        logits[next_tok] = 10.0
        return logits

    def prefill(self, prompt_tokens: Sequence[int]) -> Sequence[float]:
        self.kv_cache = list(prompt_tokens)
        last = prompt_tokens[-1] if prompt_tokens else 1
        return self._logits_for(self._next_map.get(last, 0))

    def decode_step(self, token_id: int) -> Sequence[float]:
        self.kv_cache.append(token_id)
        return self._logits_for(self._next_map.get(token_id, 0))

    def token_to_bytes(self, token_id: int) -> bytes:
        return self._bytes.get(token_id, b"")


def main() -> int:
    backend = _GoldenModelBackend()
    gen = StreamingGenerator(backend)
    expected_greedy_next_8 = [2, 3, 4, 5, 6, 7, 8, 9]

    tokens = list(gen.generate([1], GenerationConfig(max_new_tokens=8, temperature=0.0)))
    got_ids = [t.token_id for t in tokens]
    assert got_ids == expected_greedy_next_8, f"Expected {expected_greedy_next_8}, got {got_ids}"
    assert tokens[-1].finish_reason == "length"

    full_text = "".join(t.text for t in tokens)
    assert full_text == "Hello world 🚀!", f"Unexpected decoded text: {full_text!r}"

    print("ATLAS-152 PASS: StreamingGenerator generated exact expected_greedy_next_8 tokens.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
