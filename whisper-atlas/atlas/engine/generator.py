"""Streaming autoregressive generation loop for Whisper ATLAS.

Implements:
  Prefill prompt -> iterative cached decode -> sampler -> incremental UTF-8 token yield.
"""

from __future__ import annotations

import codecs
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Protocol, Sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.native.text.seeded_rng import RandomSource, SeededSampler, categorical_sample
from atlas.native.text.sampler_dry_xtc import apply_dry, apply_xtc
from atlas.native.text.sampler_mirostat import MirostatV2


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
    mirostat_tau: Optional[float] = None
    mirostat_eta: float = 0.1
    dry_multiplier: float = 0.0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1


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
    rng: Optional[RandomSource] = None,
) -> int:
    """Sample a token ID from logits (greedy when temperature <= 0)."""
    if temperature <= 0.0:
        return greedy_sample(logits)
    return categorical_sample(logits, temperature, rng if rng is not None else SeededSampler(None))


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

        rng = SeededSampler(cfg.seed)
        mirostat = (MirostatV2(tau=cfg.mirostat_tau, eta=cfg.mirostat_eta)
                    if cfg.mirostat_tau is not None else None)
        utf8 = IncrementalUtf8Decoder()
        logits = self.backend.prefill(prompt_tokens)
        history: list[int] = []

        for step in range(cfg.max_new_tokens):
            if cancel_token is not None and hasattr(cancel_token, "check"):
                cancel_token.check()

            scores = logits
            if cfg.dry_multiplier:
                scores = apply_dry(scores, history, multiplier=cfg.dry_multiplier)
            if cfg.xtc_probability:
                scores = apply_xtc(scores, probability=cfg.xtc_probability, threshold=cfg.xtc_threshold,
                                   temperature=cfg.temperature, rng=rng)
            next_id = (mirostat.sample(scores, temperature=cfg.temperature, rng=rng)
                       if mirostat is not None else sample_token(scores, temperature=cfg.temperature, rng=rng))
            if cfg.dry_multiplier:
                history.append(next_id)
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
