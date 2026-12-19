"""Phase-2 runtime: UniversalTransformer + embedded GGUF tokenizers inside AtlasRuntimeManager (ATLAS-423).

``Phase2RuntimeManager`` extends ``AtlasRuntimeManager`` so that registered models load through the
``UniversalTransformer`` engine regardless of container: dense or MoE **Safetensors** (single or sharded) and
**GGUF** including packed K-quants (Q4_K/Q6_K/...) via ``GgufTensorSource(packed_quants=True)``.  Everything else of
the manager (registry, logs, telemetry, ``generate_chat_stream``, the HTTP server that wraps it) is inherited.

Tokenizer selection per model: a GGUF with an embedded vocabulary uses ``atlas.tokenizer.universal.load_tokenizer``
(BPE or SentencePiece) with the file's own ``tokenizer.chat_template``; HF local directories likewise; fixtures with no
vocabulary at all keep the parent's explicit byte-level fallback.

Generation runs the transformer over the growing sequence (no KV cache yet), samples greedily at temperature 0 or with
top-p otherwise, honours stop tokens, and is a generator: closing it mid-stream stops generation immediately.
"""
from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import torch

from atlas.api.app import AtlasRuntimeManager, LoadedModel, _load_tokenizer, _FallbackByteTokenizer
from atlas.backends.universal_transformer import Placement, UniversalTransformer
from atlas.sources.factory import open_tensor_source
from atlas.sources.gguf_source import GgufTensorSource

SMALL_MODEL_GPU_BYTES = 256 * 1024 * 1024   # only auto-place models smaller than this on a (shared) GPU


class UniversalStreamModel:
    """Adapts a ``UniversalTransformer`` to the ``generate_stream`` contract the manager expects."""

    def __init__(self, engine: UniversalTransformer, device: str) -> None:
        self.engine, self.device = engine, device
        self.dtype = "packed" if engine.packed_nbytes() else "float32"

    def forward(self, ids):
        return self.engine.forward(ids)

    def kv_cache_snapshot(self) -> dict[str, int | str]:
        """Phase 2 recomputes the growing sequence and retains no KV tensors."""
        return {"status": "inactive", "active_requests": 0, "allocated_bytes": 0,
                "sequence_tokens": 0, "context_limit": int(getattr(self.engine.cfg, "context_length", 0) or 0)}

    def generate_stream(self, prompt_ids: list[int], *, max_tokens: int = 64, temperature: float = 0.0,
                        top_p: float = 1.0, stop_token_ids: Optional[set] = None, seed: Optional[int] = None) -> Iterator[int]:
        if not prompt_ids:
            raise ValueError("prompt must contain at least one token")
        stops = set(stop_token_ids or ())
        rng = random.Random(seed)
        ids = list(prompt_ids)
        for _ in range(max_tokens):
            logits = self.engine.forward(ids)[-1].float()
            nxt = self._sample(logits, temperature, top_p, rng)
            if nxt in stops:
                return
            ids.append(nxt)
            yield nxt

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_p: float, rng: random.Random) -> int:
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            keep = (torch.cumsum(sp, 0) - sp) < top_p
            sp = sp * keep
            probs = torch.zeros_like(probs).scatter_(0, si, sp / sp.sum())
        u, acc = rng.random(), 0.0
        for i, p in enumerate(probs.tolist()):
            acc += p
            if u <= acc:
                return i
        return int(torch.argmax(probs).item())


class _EmbeddedTokenizerAdapter:
    """Gives ``UniversalTokenizer`` the encode_chat/encode_text/decode_tokens/stop_ids surface of the manager."""

    def __init__(self, tok: Any, chat_template: Optional[Any]) -> None:
        self.tok, self.template = tok, chat_template

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        text = None
        if self.template is not None:
            try:
                text = self.template.format(messages, add_generation_prompt=True)
            except Exception:
                text = None
        if text is None:
            text = "".join(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n" for m in messages)
            text += "<|im_start|>assistant\n"
        return list(self.tok.encode(text))

    def encode_text(self, text: str) -> list[int]:
        return list(self.tok.encode(text))

    def decode_tokens(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def stop_ids(self) -> set[int]:
        eos = self.tok.eos_token_id
        if callable(eos):  # UniversalTokenizer exposes it as a method
            eos = eos()
        return {int(eos)} if isinstance(eos, int) else set()


def load_phase2_tokenizer(model_path: str) -> Any:
    """Embedded GGUF vocabulary -> universal tokenizer; HF dir -> universal; no vocabulary -> parent's byte fallback."""
    p = Path(model_path)
    if p.suffix.lower() == ".gguf":
        with GgufTensorSource(p) if False else _MetaOnly(p) as meta:
            has_vocab = bool(meta.get("tokenizer.ggml.tokens"))
            template = None
            if meta.get("tokenizer.chat_template"):
                try:
                    from atlas.tokenizer.gguf_chat_template import GgufChatTemplate
                    template = GgufChatTemplate.from_metadata(meta)
                except Exception:
                    template = None
        if has_vocab:
            from atlas.tokenizer.universal import load_tokenizer
            return _EmbeddedTokenizerAdapter(load_tokenizer(p), template)
        return _FallbackByteTokenizer()
    return _load_tokenizer(model_path)


class _MetaOnly:
    """Context manager returning GGUF metadata, opening K-quant files in packed mode (header read only)."""

    def __init__(self, path: Path) -> None:
        self.src = GgufTensorSource(path, packed_quants=True)

    def __enter__(self) -> dict:
        return self.src.metadata()

    def __exit__(self, *_: object) -> None:
        self.src.close()


class Phase2RuntimeManager(AtlasRuntimeManager):
    """AtlasRuntimeManager whose models run on ``UniversalTransformer`` (Safetensors and K-quant/I-quant GGUF)."""

    def load_model(self, alias_or_id: str, device: str | None = None) -> LoadedModel:  # type: ignore[override]
        with self._lock:
            rec = self.registry.get_model(alias_or_id)
            if rec is None:
                raise KeyError(f"Model not registered: {alias_or_id}")
            key = rec.alias or rec.model_id
            if key in self._loaded:
                return self._loaded[key]
            dev = device or ("cuda:0" if torch.cuda.is_available() and rec.total_bytes < SMALL_MODEL_GPU_BYTES else "cpu")
            self.log("INFO", "loader", f"Loading {key} ({rec.model_format}, {rec.total_bytes} B) onto {dev} via UniversalTransformer")
            t0 = time.perf_counter()
            if rec.model_format == "gguf":
                src = GgufTensorSource(rec.canonical_path, packed_quants=True)
            else:
                src = open_tensor_source(rec.canonical_path)
            try:
                engine = UniversalTransformer.from_source(src)
                if dev != "cpu":   # rebuild with the requested placement (the weights are re-read from the same mmap)
                    engine = UniversalTransformer.from_source(src, placement=Placement.uniform(engine.cfg.layers, dev))
                tok = load_phase2_tokenizer(rec.canonical_path)
            except Exception:
                src.close()
                raise
            lm = LoadedModel(alias=key, model_id=rec.model_id, source_path=rec.canonical_path, device=dev,
                             dtype="packed" if engine.packed_nbytes() else "float32", source=src,
                             model=UniversalStreamModel(engine, dev), tokenizer=tok,
                             load_seconds=time.perf_counter() - t0, vram_bytes=0)
            self._loaded[key] = lm
            self.log("INFO", "loader", f"Loaded {key} in {lm.load_seconds:.2f}s ({engine.summary()['arch']}, "
                                       f"{engine.packed_nbytes()} packed bytes)")
            return lm
